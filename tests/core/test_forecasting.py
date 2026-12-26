"""Forecasters, conformal forecast intervals, their metrics and the adapter."""

import types

import numpy as np
import pytest
import torch

import pyhealth.benchmarks.cpbench.adapters.forecast as adapter
from pyhealth.benchmarks.cpbench.shared.forecast_metrics import FORECAST_METRICS, forecast_metrics
from pyhealth.calib.predictioninterval.forecast import ConformalForecastIntervals, conformal_quantile
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import (
    GRUForecaster, LastValueForecaster, LinearForecaster, TCNForecaster, TransformerForecaster,
)

L, H, C = 8, 3, 2
INPUT = {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}
OUTPUT = {"y": "tensor"}


def _ramp(n, slope):
    base = np.arange(L + H)[:, None] * slope
    out = []
    for i in range(n):
        offset = np.random.default_rng(i).normal(size=(1, C))
        series = base + offset
        out.append({"patient_id": f"p{i}", "x": series[:L].astype(np.float32), "x_time": np.arange(L, dtype=np.float32),
                    "y_time": np.arange(L, L + H, dtype=np.float32), "y": series[L:].astype(np.float32)})
    return out


def _data(n=64, slope=0.5):
    return create_sample_dataset(_ramp(n, slope), INPUT, OUTPUT)


def _batch(samples):
    return {k: torch.tensor(np.stack([s[k] for s in samples])) for k in ("x", "x_time", "y_time", "y")}


def test_last_value_forecaster_repeats_the_last_value_and_scores_by_hand():
    data = _data(4)
    model = LastValueForecaster(data).eval()
    batch = _batch(_ramp(4, 0.5))
    out = model(**batch)
    assert torch.allclose(out["y_prob"], batch["x"][:, -1:, :].expand(-1, H, -1))
    expected = ((batch["y"] - batch["x"][:, -1:, :]) ** 2).mean()
    assert float(out["loss"]) == pytest.approx(float(expected), rel=1e-5)
    assert set(out) == {"y_prob", "y_true", "loss"} and model.mode == "forecast" and model.label_processors == {}


def test_missing_targets_are_left_out_of_the_loss_and_no_target_means_no_loss():
    model = LastValueForecaster(_data(4)).eval()
    batch = _batch(_ramp(4, 0.5))
    batch["y"][0, 0, 0] = float("nan")
    assert torch.isfinite(model(**batch)["loss"])
    assert "loss" not in model(x=batch["x"])


@pytest.mark.parametrize("cls", [LinearForecaster, GRUForecaster, TCNForecaster, TransformerForecaster])
def test_every_forecaster_returns_the_right_shape_and_trains(cls):
    data = _data(64, slope=0.5)
    model = cls(data)
    batch = _batch(_ramp(64, 0.5))
    out = model(**batch)
    assert tuple(out["y_prob"].shape) == (64, H, C)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    first = float(out["loss"])
    for _ in range(60):
        optimiser.zero_grad()
        model(**batch)["loss"].backward()
        optimiser.step()
    assert float(model(**batch)["loss"]) < first * 0.8 or first < 1e-3


def test_linear_forecaster_learns_a_ramp():
    data = _data(200, slope=0.5)
    model = LinearForecaster(data)
    batch = _batch(_ramp(200, 0.5))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        optimiser.zero_grad()
        model(**batch)["loss"].backward()
        optimiser.step()
    assert float(model(**batch)["loss"]) < 0.02          # persistence would give about 0.25 * (1 + 4 + 9) / 3


def test_forecaster_input_checks():
    data = _data(4)
    model = LastValueForecaster(data)
    with pytest.raises(KeyError, match="Missing"):
        model(y=torch.zeros(1, H, C))
    with pytest.raises(ValueError, match="x must have shape"):
        model(x=torch.zeros(2, L + 1, C))
    with pytest.raises(ValueError, match="input_key"):
        LastValueForecaster(data, input_key="nope")
    with pytest.raises(ValueError, match="target_key"):
        LastValueForecaster(data, target_key="nope")


def test_conformal_quantile():
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.25) == 4.0
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == 3.0
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.1) == float("inf")


def _world(n, seed, noise=1.0):
    rng = np.random.default_rng(seed)
    forecast = rng.normal(size=(n, H, C))
    steps = (1.0 + np.arange(H))[None, :, None]
    truth = forecast + noise * rng.normal(size=(n, H, C)) * steps          # errors grow with the horizon
    return forecast, truth


@pytest.mark.parametrize("mode", ["step", "joint"])
def test_coverage_guarantees_hold_on_fresh_windows(mode):
    rng_seeds = range(20)
    coverage, joint = [], []
    test_f, test_t = _world(4000, seed=99)
    for seed in rng_seeds:
        cal_f, cal_t = _world(150, seed=seed)
        lower, upper = ConformalForecastIntervals(alpha=0.2, mode=mode).calibrate(cal_f, cal_t).intervals(test_f)
        inside = (test_t >= lower) & (test_t <= upper)
        coverage.append(inside.mean())
        joint.append(inside.all(axis=(1, 2)).mean())
    if mode == "step":
        assert np.mean(coverage) >= 0.8 - 0.015
        assert np.mean(joint) < 0.8                                         # whole-window coverage is lower
    else:
        assert np.mean(joint) >= 0.8 - 0.015


def test_step_intervals_widen_with_the_horizon_and_joint_ones_do_not():
    cal_f, cal_t = _world(500, seed=1)
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(cal_f, cal_t).intervals(cal_f[:3])
    w = (upper - lower)[0, :, 0]
    assert w[0] < w[1] < w[2]
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="joint").calibrate(cal_f, cal_t).intervals(cal_f[:3])
    assert np.ptp(upper - lower) == 0


def test_normalized_intervals_follow_the_context_volatility():
    n = 600
    rng = np.random.default_rng(3)
    scale = np.where(rng.random(n) < 0.5, 0.2, 2.0)
    context = rng.normal(size=(n, 10, C)) * scale[:, None, None]
    forecast = np.zeros((n, H, C))
    truth = rng.normal(size=(n, H, C)) * scale[:, None, None]
    model = ConformalForecastIntervals(alpha=0.1, mode="normalized").calibrate(forecast, truth, context=context)
    lower, upper = model.intervals(forecast, context=context)
    wide = (upper - lower)[scale > 1].mean()
    narrow = (upper - lower)[scale < 1].mean()
    assert wide > 5 * narrow
    inside = (truth >= lower) & (truth <= upper)
    assert abs(inside[scale > 1].mean() - inside[scale < 1].mean()) < 0.06   # similar coverage in both regimes
    with pytest.raises(ValueError, match="context"):
        ConformalForecastIntervals(mode="normalized").calibrate(forecast, truth)


def test_aci_keeps_the_long_run_coverage_when_the_errors_grow():
    rng = np.random.default_rng(4)
    cal_f = np.zeros((300, 2, 1))
    cal_t = rng.normal(size=cal_f.shape)
    n = 3000
    scale = np.linspace(1.0, 3.0, n)[:, None, None]
    truth = rng.normal(size=(n, 2, 1)) * scale
    forecast = np.zeros_like(truth)
    adaptive = ConformalForecastIntervals(alpha=0.1, mode="aci", gamma=0.02).calibrate(cal_f, cal_t)
    lower, upper = adaptive.intervals(forecast, truth=truth)
    aci_cover = ((truth >= lower) & (truth <= upper)).mean()
    lower, upper = ConformalForecastIntervals(alpha=0.1, mode="step").calibrate(cal_f, cal_t).intervals(forecast)
    static_cover = ((truth >= lower) & (truth <= upper)).mean()
    assert static_cover < 0.8 and abs(aci_cover - 0.9) < 0.03
    with pytest.raises(ValueError, match="truth"):
        adaptive.intervals(forecast)


def test_method_validation_and_shapes():
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"mode": "other"}, {"gamma": 0.0}, {"scale_floor": 0.0}):
        with pytest.raises(ValueError):
            ConformalForecastIntervals(**bad)
    with pytest.raises(TypeError):
        ConformalForecastIntervals(alpha="0.1")
    with pytest.raises(RuntimeError, match="calibrated"):
        ConformalForecastIntervals().intervals(np.zeros((1, H, C)))
    model = ConformalForecastIntervals()
    with pytest.raises(ValueError, match="shape"):
        model.calibrate(np.zeros((3, H, C)), np.zeros((3, H, C + 1)))
    with pytest.raises(ValueError, match="empty"):
        model.calibrate(np.zeros((0, H, C)), np.zeros((0, H, C)))
    model.calibrate(np.zeros((10, H, C)), np.ones((10, H, C)))
    with pytest.raises(ValueError, match="like the calibration"):
        model.intervals(np.zeros((2, H + 1, C)))


def test_too_few_calibration_windows_give_unbounded_intervals():
    model = ConformalForecastIntervals(alpha=0.05).calibrate(np.zeros((5, H, C)), np.ones((5, H, C)))
    lower, upper = model.intervals(np.zeros((2, H, C)))
    assert np.isinf(upper).all()


def test_metrics_by_hand():
    lo, up = np.zeros((2, 2, 1)), np.ones((2, 2, 1))
    truth = np.array([[[0.5], [0.5]], [[0.5], [2.0]]])
    m = forecast_metrics(lo, up, truth + 0.1, truth, FORECAST_METRICS)
    assert m["coverage"] == 0.75 and m["joint_coverage"] == 0.5
    assert m["coverage_min_step"] == 0.5 and m["coverage_last_step"] == 0.5
    assert m["interval_width"] == 1.0 and m["interval_width_last_step"] == 1.0 and m["unbounded_rate"] == 0.0
    assert m["mae"] == pytest.approx(0.1) and m["mse"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="unknown forecast metrics"):
        forecast_metrics(lo, up, truth, truth, ["rmse"])


def test_metrics_ignore_unobserved_values_and_count_unbounded_intervals():
    lo, up = np.zeros((1, 2, 1)), np.array([[[1.0], [np.inf]]])
    truth = np.array([[[0.5], [np.nan]]])
    m = forecast_metrics(lo, up, truth, truth, ["coverage", "unbounded_rate", "interval_width", "joint_coverage"])
    assert m["coverage"] == 1.0 and m["unbounded_rate"] == 0.5 and m["interval_width"] == 1.0 and m["joint_coverage"] == 1.0


def test_registered_with_the_harness():
    from pyhealth.benchmarks.cpbench.adapters import ADAPTERS

    assert ADAPTERS[ConformalForecastIntervals] is adapter


def _evaluation(mode="step", metrics=None, options=None):
    params = {"method": {"class": ConformalForecastIntervals, "params": {"alpha": 0.2, "mode": mode}, "options": options if options is not None else {"calibration_kwargs": {}}},
              "metrics": metrics or ["coverage", "interval_width", "mae"],
              "protocol": {"order": "dataset", "feedback": "none", "batch_size": 8}}
    return types.SimpleNamespace(params=params)


def _fake(monkeypatch, mode):
    cal_f, cal_t = _world(300, seed=5)
    test_f, test_t = _world(200, seed=6)
    context = np.random.default_rng(0).normal(size=(500, 10, C))
    parts = {"calibration": {"y_prob": cal_f, "y_true": cal_t, "batch:x": context[:300]}, "test": {"y_prob": test_f, "y_true": test_t, "batch:x": context[300:]}}
    monkeypatch.setattr(adapter, "prepare_evaluation", lambda ev, required, outputs, cache_dir: (ev.params, {}, types.SimpleNamespace()))
    monkeypatch.setattr(adapter, "collect_model_predictions", lambda model, splits, fields, batch_size: parts)


@pytest.mark.parametrize("mode", ["step", "joint", "normalized", "aci"])
def test_adapter_runs_every_mode(monkeypatch, mode):
    _fake(monkeypatch, mode)
    result = adapter.run(_evaluation(mode), None)
    assert result.status == "success" and 0.7 < result.metrics["coverage"] <= 1.0
    assert result.metadata["horizon"] == H and result.metadata["channels"] == C and result.metadata["mode"] == mode


def test_adapter_asks_for_the_context_only_when_needed():
    assert adapter.required_model_outputs(_evaluation("step"))["test"] == ("y_prob",)
    assert adapter.required_model_outputs(_evaluation("normalized"))["calibration"] == ("y_prob", "batch:x")


def test_adapter_rejects_bad_options_and_metrics(monkeypatch):
    _fake(monkeypatch, "step")
    with pytest.raises(TypeError, match="calibration_kwargs"):
        adapter.run(_evaluation(options={"calibration_kwargs": {"x": 1}}), None)
    with pytest.raises(TypeError, match="unsupported"):
        adapter.run(_evaluation(options={"other": 1}), None)
    with pytest.raises(ValueError, match="unknown forecast metrics"):
        adapter.run(_evaluation(metrics=["rmse"]), None)


def test_benchmark_can_store_and_reload_forecaster_outputs(tmp_path):
    """The harness names the model mode in the stored predictions; a forecaster must have one."""
    from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import _prediction_metadata
    from pyhealth.benchmarks.cpbench.shared.model_outputs import load_model_predictions, save_model_predictions

    data = _data(8)
    model = LastValueForecaster(data)
    metadata = _prediction_metadata(model, {})
    assert metadata["mode"] == "forecast" and metadata["label_key"] == "y" and metadata["class_labels"] is None
    forecast, truth = _world(5, seed=0)
    values = {"calibration": {"y_prob": forecast, "y_true": truth}}
    save_model_predictions(values, tmp_path / "m.npz", **metadata)
    loaded, stored = load_model_predictions(tmp_path / "m.npz")
    assert stored["mode"] == "forecast" and np.allclose(loaded["calibration"]["y_prob"], forecast)


def test_forecast_predictions_may_have_unobserved_targets_but_not_unobserved_outputs(tmp_path):
    from pyhealth.benchmarks.cpbench.shared.model_outputs import load_model_predictions, save_model_predictions

    forecast, truth = _world(4, seed=1)
    truth[0, 1, 0] = np.nan
    context = np.random.default_rng(0).normal(size=(4, 6, C)); context[1, 2, 1] = np.nan
    values = {"test": {"y_prob": forecast, "y_true": truth, "batch:x": context}}
    save_model_predictions(values, tmp_path / "ok.npz", mode="forecast", label_key="y", class_labels=None)
    loaded, _ = load_model_predictions(tmp_path / "ok.npz")
    assert np.isnan(loaded["test"]["y_true"]).sum() == 1 and np.isnan(loaded["test"]["batch:x"]).sum() == 1
    broken = {"test": {"y_prob": np.where(np.arange(forecast.size).reshape(forecast.shape) == 3, np.nan, forecast), "y_true": truth}}
    with pytest.raises(ValueError, match="non-finite"):
        save_model_predictions(broken, tmp_path / "bad.npz", mode="forecast", label_key="y", class_labels=None)
    with pytest.raises(ValueError, match="non-finite"):
        save_model_predictions({"test": {"y_prob": forecast, "y_true": truth}}, tmp_path / "bad2.npz", mode="regression", label_key="y", class_labels=None)


def test_cached_forecast_predictions_merge_with_new_outputs_when_targets_have_gaps():
    from pyhealth.benchmarks.cpbench.shared.model_outputs import _SAMPLE_HASH as _SH, _merge_model_predictions

    truth = np.array([[[1.0], [np.nan]], [[np.nan], [2.0]]])
    cached = {"y_true": truth, "y_prob": np.zeros_like(truth), _SH: np.array(["a", "b"])}
    new = {"y_true": truth.copy(), "batch:x": np.ones((2, 3, 1)), _SH: np.array(["a", "b"])}
    merged = _merge_model_predictions(cached, new)
    assert set(merged) >= {"y_prob", "batch:x"}
    other = {"y_true": truth + 1.0, _SH: np.array(["a", "b"])}
    with pytest.raises(ValueError, match="different sample ordering"):
        _merge_model_predictions(cached, other)


def test_gaussian_and_uncorrected_baselines_by_hand():
    forecast = np.zeros((5, 2, 1))
    truth = np.array([1.0, -1.0, 2.0, 0.0, 3.0]).reshape(5, 1, 1).repeat(2, axis=1)
    gaussian = ConformalForecastIntervals(alpha=0.1, mode="gaussian").calibrate(forecast, truth)
    from scipy.stats import norm

    signed = truth[:, 0, 0]
    assert gaussian.bias[0, 0] == pytest.approx(signed.mean())
    assert gaussian.width[0, 0] == pytest.approx(norm.ppf(0.95) * signed.std(ddof=1))
    lower, upper = gaussian.intervals(np.zeros((1, 2, 1)))
    assert (lower + upper)[0, 0, 0] / 2 == pytest.approx(signed.mean())
    plain = ConformalForecastIntervals(alpha=0.2, mode="uncorrected").calibrate(forecast, truth)
    assert plain.width[0, 0] == pytest.approx(np.quantile(np.abs(signed), 0.8))
    conformal = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(forecast, truth)
    assert plain.width[0, 0] <= conformal.width[0, 0] + 1e-12


def test_gaussian_baseline_ignores_unobserved_targets():
    forecast = np.zeros((6, 1, 1))
    truth = np.array([1.0, np.nan, 2.0, -1.0, np.nan, 0.5]).reshape(6, 1, 1)
    model = ConformalForecastIntervals(alpha=0.1, mode="gaussian").calibrate(forecast, truth)
    observed = truth[np.isfinite(truth)]
    assert model.bias[0, 0] == pytest.approx(observed.mean())
    assert np.isfinite(model.width).all()


def test_aci_does_not_learn_from_unobserved_values():
    cal_f, cal_t = _world(200, seed=1)
    test_f, test_t = _world(60, seed=2)
    model = ConformalForecastIntervals(alpha=0.2, mode="aci", gamma=0.05).calibrate(cal_f, cal_t)
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(cal_f, cal_t).intervals(test_f)
    start = (upper - lower) / 2
    nothing = np.full(test_t.shape, np.nan)
    for forecast, truth in ((test_f, nothing), (nothing, test_t)):
        np.testing.assert_allclose(model._aci(forecast, truth), start)
    # with every other window missing, the observed windows get the widths they would get on their own
    gaps = test_t.copy()
    gaps[::2] = np.nan
    np.testing.assert_allclose(model._aci(test_f, gaps)[1::2], model._aci(test_f[1::2], test_t[1::2]))
