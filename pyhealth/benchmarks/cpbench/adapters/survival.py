"""Survival evaluation: lower bounds and calibrated curves under right censoring."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.predictioninterval.survival import _kaplan_meier, _percentile_times
from pyhealth.metrics.survival_curve import d_calibration, survival_curve_metrics_fn
from pyhealth.models import BaseModel

BOUND_METRICS = (
    "miscoverage_lower",
    "miscoverage_upper",
    "miscoverage_ipcw",
    "mean_lower_bound",
    "median_lower_bound",
)
CURVE_METRICS = ("concordance", "ibs", "d_calibration_statistic", "d_calibration_p_value")
_OWN = (*BOUND_METRICS, *CURVE_METRICS)
SURVIVAL_METRICS = (*_OWN, *(f"raw_{name}" for name in _OWN))


class CensoringModel(BaseModel):
    """A survival model trained on the censoring time: the event indicator is flipped.

    ``base`` is the survival model class, built with ``base_params``. Wrapping it lets
    the censoring model train and checkpoint like any other model, on the same data.

    Examples:
        >>> censoring = CensoringModel(dataset, base=SurvivalMDN)  # doctest: +SKIP
    """

    def __init__(self, dataset, base, base_params=None):
        super().__init__(dataset)
        self.inner = base(dataset=dataset, **(base_params or {}))
        self.event_key = getattr(self.inner, "event_key", "event")

    @property
    def label_processors(self):
        """None, as for the survival model it wraps."""
        return {}

    @property
    def time_grid(self):
        """Times of the wrapped model's survival curves."""
        return self.inner.time_grid

    def forward(self, **kwargs):
        """The wrapped model's outputs for censoring as the event."""
        kwargs[self.event_key] = 1.0 - kwargs[self.event_key]
        return self.inner(**kwargs)


def _censoring_model(evaluation, roles, cache_dir):
    """Train (or load) the censoring twin of the evaluation's model."""
    params = dict(evaluation.params)
    spec = dict(params["model"])
    params["model"] = {
        **spec,
        "class": CensoringModel,
        "params": {"base": spec["class"], "base_params": dict(spec.get("params", {}))},
    }
    _, _, model = prepare_evaluation(Evaluation(params), required=roles, cache_dir=cache_dir)
    return model


def survival_metrics(duration, event, lower, curves, grid, names):
    """Metrics of lower bounds and survival curves on right-censored test data.

    A patient is miscovered when the event time is below the bound, which censoring
    can hide: ``miscoverage_lower`` counts events observed before the bound,
    ``miscoverage_upper`` also every patient censored before it, so the true rate
    lies between them. ``miscoverage_ipcw`` estimates it by weighting each observed
    miscovered event by ``1 / G(t-)``, ``G`` being the Kaplan-Meier censoring curve of
    the test data; it assumes censoring independent of the features and event time.
    ``concordance`` (Antolini) and ``ibs`` (integrated Brier score) come from
    :mod:`pyhealth.metrics.survival_curve`, ``d_calibration_*`` from Haider et al.

    Examples:
        >>> out = survival_metrics(
        ...     [1.0, 3.0, 1.0, 3.0], [1, 1, 0, 0], np.full(4, 2.0), None, None,
        ...     ["miscoverage_lower", "miscoverage_upper", "mean_lower_bound"],
        ... )
        >>> out["miscoverage_lower"], out["miscoverage_upper"], out["mean_lower_bound"]
        (0.25, 0.5, 2.0)
    """
    unknown = set(names) - set(_OWN)
    if unknown:
        raise ValueError(f"unknown survival metrics: {sorted(unknown)}; choose from {SURVIVAL_METRICS}")
    duration = np.asarray(duration, dtype=float).reshape(-1)
    event = np.asarray(event).reshape(-1).astype(bool)
    lower = np.asarray(lower, dtype=float).reshape(-1)
    seen = event & (duration < lower)
    out = {}

    for name in names:
        if name == "miscoverage_lower":
            out[name] = seen.mean()
        elif name == "miscoverage_upper":
            out[name] = (duration < lower).mean()
        elif name == "miscoverage_ipcw":
            times, censoring = _kaplan_meier(duration, ~event)
            before = np.searchsorted(times, duration[seen], side="left")
            weights = np.concatenate([[1.0], censoring])[before]
            out[name] = (1.0 / weights).sum() / len(duration)
        elif name == "mean_lower_bound":
            out[name] = lower.mean()
        elif name == "median_lower_bound":
            out[name] = np.median(lower)

    wanted = [name for name in names if name in CURVE_METRICS]
    if wanted:
        grid = np.asarray(grid, dtype=float)
        points = grid if grid[0] == 0 else np.concatenate([[0.0], grid])
        values = np.asarray(curves, dtype=float)
        if grid[0] != 0:
            values = np.concatenate([np.ones((len(values), 1)), values], axis=1)

        def predict(times):
            return np.stack([np.interp(times, points, row) for row in values])

        if {"concordance", "ibs"} & set(wanted):
            scores = survival_curve_metrics_fn(duration, event.astype(int), predict, (1e-8,))
            out["concordance"], out["ibs"] = scores["c_td"], scores["ibs"]
        if {"d_calibration_statistic", "d_calibration_p_value"} & set(wanted):
            own = np.array([np.interp(t, points, row) for t, row in zip(duration, values)])
            result = d_calibration(np.clip(own, 0.0, 1.0), event.astype(int))
            out["d_calibration_statistic"] = result["statistic"]
            out["d_calibration_p_value"] = result["p_value"]

    return {name: float(out[name]) for name in names}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate a survival method and score its test bounds and curves.

    Names starting ``raw_`` score the model before calibration (its own ``alpha``
    percentile time as the bound), so one run shows what calibration changed.
    The Kaplan-Meier curve for censored calibration patients comes from the training
    split, or with ``method.options.km_data: calibration`` from the calibration split.
    ``method.options`` also accepts ``calibration_kwargs``.

    A method that needs a censoring model (``DRCOSARC``) gets the same model
    architecture and training settings, trained with the event indicator flipped.

    Trained checkpoints are reused from the cache; model outputs are not cached,
    since survival models need the duration and event to run.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs", "km_data"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    km_data = options.get("km_data", "train")
    if km_data not in ("train", "calibration"):
        raise ValueError("method.options.km_data must be 'train' or 'calibration'")
    names = list(evaluation.params["metrics"])
    unknown = set(names) - set(SURVIVAL_METRICS)
    if unknown:
        raise ValueError(f"unknown survival metrics: {sorted(unknown)}; choose from {SURVIVAL_METRICS}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    roles = ("calibration", "test") + (("train",) if km_data == "train" else ())
    params, splits, model = prepare_evaluation(evaluation, required=roles, cache_dir=cache_dir)
    method = params["method"]["class"]
    models = (model,)
    if getattr(method, "needs_censoring_model", False):
        models += (_censoring_model(evaluation, roles, cache_dir),)
    predictor = method(*models, **params["method"].get("params", {}))
    extra = (splits["train"],) if km_data == "train" else ()
    predictor.calibrate(splits["calibration"], *extra, **(options.get("calibration_kwargs") or {}))
    predictor.eval()
    keys = (*model.feature_keys, *model.label_keys)

    def predict_batch(batch):
        arguments = {key: batch[key] for key in keys}
        with torch.no_grad():
            raw = model(**arguments)["y_prob"].detach().cpu().numpy()
            out = predictor(**arguments)
        return {
            "raw_y_prob": raw,
            **{
                name: out[name].detach().cpu().numpy()
                for name in ("y_true", "y_prob", "y_quantiles", "y_lower")
                if name in out  # y_quantiles only from methods that calibrate curves
            },
        }

    predictions = collect_predictions(
        splits["test"], params["protocol"].get("batch_size", 32), predict_batch
    )
    duration, event = predictions["y_true"][:, 0], predictions["y_true"][:, 1]
    grid = predictor.time_grid
    predictions["raw_y_lower"] = _percentile_times(
        predictions["raw_y_prob"].astype(float), grid, np.array([predictor.alpha])
    )[:, 0]

    metrics = survival_metrics(
        duration, event, predictions["y_lower"], predictions["y_prob"], grid,
        [name for name in names if not name.startswith("raw_")],
    )
    raw = survival_metrics(
        duration, event, predictions["raw_y_lower"], predictions["raw_y_prob"], grid,
        [name[len("raw_"):] for name in names if name.startswith("raw_")],
    )
    metrics.update({f"raw_{name}": value for name, value in raw.items()})

    metadata = {
        "n_calibration": len(splits["calibration"]),
        "n_test": len(duration),
        "test_censored_fraction": float(1.0 - event.mean()),
    }
    result = Result("success", metrics, metadata)

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
