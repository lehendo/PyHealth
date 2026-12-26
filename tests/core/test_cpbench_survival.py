"""Survival methods through CPBench."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters.survival import (
    SURVIVAL_METRICS,
    CensoringModel,
    survival_metrics,
)
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.predictioninterval import (
    DRCOSARC,
    ConformalizedSurvivalDistribution,
)
from pyhealth.calib.predictioninterval.survival import _percentile_times
from pyhealth.datasets import (
    PatientSplit,
    SampleBuilder,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import SurvivalMDN
from pyhealth.tasks import BaseTask
from tests.core.test_cpbench_redraws import BLOCKS, document

METRICS = list(SURVIVAL_METRICS)


class Dataset:
    """Exponential event times with rate exp(x0), exponential censoring."""

    def __init__(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 3)) * 0.5
        t = rng.exponential(np.exp(-x[:, 0])) + 0.01
        c = rng.exponential(3.0, n) + 0.01
        self.samples = [
            {"patient_id": f"p{i}", "features": x[i].tolist(),
             "duration": [float(min(t[i], c[i]))], "event": [float(t[i] <= c[i])]}
            for i in range(n)
        ]

    def set_task(self, task, *, split, input_processors=None, output_processors=None):
        builder = SampleBuilder(
            task.input_schema, task.output_schema,
            input_processors=input_processors, output_processors=output_processors,
        )
        builder.fit(self.samples, split=split)
        return tuple(
            create_sample_dataset(
                [self.samples[int(i)] for i in rows], task.input_schema, task.output_schema,
                input_processors=builder.input_processors, output_processors=builder.output_processors,
            )
            for rows in builder.split_indices
        )


class Task(BaseTask):
    task_name = "synthetic_survival"
    input_schema = {"features": "tensor"}
    output_schema = {"duration": "tensor", "event": "tensor"}

    def __call__(self, sample):
        return [sample]


def evaluation(*, alpha=0.2, options=None, metrics=METRICS, feedback="none"):
    return Evaluation({
        "dataset": {"class": Dataset, "params": {}},
        "task": {"class": Task, "params": {}},
        "model": {"class": SurvivalMDN, "params": {"hidden_dim": 8, "num_components": 3},
                  "training": {"epochs": 2}},
        "method": {"class": ConformalizedSurvivalDistribution, "params": {"alpha": alpha, "repeats": 50},
                   "options": {"calibration_kwargs": {}} if options is None else options},
        "metrics": list(metrics),
        "protocol": {
            "split": {"class": PatientSplit, "params": {"ratios": [0.4, 0.3, 0.3], "seed": 2}},
            "seed": 2, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": feedback,
        },
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


def direct(item, km_data):
    with _seeded(2):
        _, splits, model = preparation.prepare_evaluation(item, required=("train", "calibration", "test"))
        method = ConformalizedSurvivalDistribution(model, alpha=0.2, repeats=50)
        extra = (splits["train"],) if km_data == "train" else ()
        method.calibrate(splits["calibration"], *extra)
        batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
        arguments = {k: batch[k] for k in ("features", "duration", "event")}
        with torch.no_grad():
            raw = model(**arguments)["y_prob"].numpy()
            out = method(**arguments)
    return method, out, raw


class TestMetrics(unittest.TestCase):
    def test_censoring_bounds_and_weights_by_hand(self):
        # censored at 1, 2 and 3; events at 0.5, 3 and 4 (a censoring and an event tie at 3)
        duration = [0.5, 1.0, 2.0, 3.0, 3.0, 4.0]
        event = [1, 0, 0, 1, 0, 1]
        lower = np.array([3.5, 3.5, 3.5, 3.5, 3.5, 0.5])
        out = survival_metrics(duration, event, lower, None, None,
                               ["miscoverage_lower", "miscoverage_upper", "miscoverage_ipcw", "median_lower_bound"])
        self.assertAlmostEqual(out["miscoverage_lower"], 2 / 6)
        self.assertAlmostEqual(out["miscoverage_upper"], 5 / 6)
        # G(t-) is 1 up to 1.0; just before 3.0 it is 4/5 * 3/4 = 3/5
        self.assertAlmostEqual(out["miscoverage_ipcw"], (1 + 5 / 3) / 6)
        self.assertEqual(out["median_lower_bound"], 3.5)

    def test_without_censoring_the_three_rates_agree(self):
        out = survival_metrics([1.0, 2.0, 3.0], [1, 1, 1], [1.5, 1.5, 4.0], None, None,
                               ["miscoverage_lower", "miscoverage_upper", "miscoverage_ipcw"])
        for value in out.values():
            self.assertAlmostEqual(value, 2 / 3)

    def test_curve_metrics_prefer_the_right_curves(self):
        rng = np.random.default_rng(0)
        rate = np.exp(rng.normal(size=300))
        duration = rng.exponential(1 / rate)
        event = np.ones(300, int)
        grid = np.linspace(0.01, 20, 400)
        names = ["concordance", "ibs", "d_calibration_statistic", "d_calibration_p_value"]
        right = survival_metrics(duration, event, duration, np.exp(-np.outer(rate, grid)), grid, names)
        wrong = survival_metrics(duration, event, duration, np.exp(-np.outer(rate * 5, grid)), grid, names)
        self.assertGreater(right["concordance"], 0.65)
        self.assertLess(right["ibs"], wrong["ibs"])
        self.assertGreater(right["d_calibration_p_value"], 0.01)
        self.assertLess(wrong["d_calibration_p_value"], 1e-6)
        self.assertGreater(wrong["d_calibration_statistic"], right["d_calibration_statistic"])
        with_zero = survival_metrics(duration, event, duration, np.exp(-np.outer(rate, np.r_[0, grid])), np.r_[0, grid], names)
        self.assertAlmostEqual(with_zero["ibs"], right["ibs"], places=4)

    def test_curves_start_at_one_before_the_first_grid_time(self):
        seen = []

        def record(probabilities, events):
            seen.append(probabilities.tolist())
            return {"statistic": 0.0, "p_value": 1.0}

        with patch("pyhealth.benchmarks.cpbench.adapters.survival.d_calibration", record):
            survival_metrics([0.5, 1.5], [1, 1], [0.0, 0.0], [[0.2, 0.1], [0.6, 0.4]], [1.0, 2.0],
                             ["d_calibration_p_value"])
        np.testing.assert_allclose(seen[0], [0.6, 0.5])

    def test_unknown_metric(self):
        with self.assertRaisesRegex(ValueError, "unknown survival metrics"):
            survival_metrics([1.0], [1], [1.0], None, None, ["set_size"])


class TestAdapter(unittest.TestCase):
    def test_equals_the_method_run_directly(self):
        for km_data in ("train", "calibration"):
            with self.subTest(km_data=km_data):
                item = evaluation(options={"calibration_kwargs": {}, "km_data": km_data})
                calls = []
                original = ConformalizedSurvivalDistribution.calibrate

                def record(self, *args, **kwargs):
                    calls.append([len(a) for a in args])
                    return original(self, *args, **kwargs)

                with patch.object(ConformalizedSurvivalDistribution, "calibrate", record):
                    result = run(item)
                self.assertEqual(result.status, "success", result.metadata)
                self.assertEqual(calls, [[120, 160]] if km_data == "train" else [[120]])
                method, out, raw = direct(item, km_data)
                truth = out["y_true"].numpy()
                expected = survival_metrics(
                    truth[:, 0], truth[:, 1], out["y_lower"].numpy(), out["y_prob"].numpy(),
                    method.time_grid, [n for n in METRICS if not n.startswith("raw_")],
                )
                for name, value in expected.items():
                    self.assertAlmostEqual(result.metrics[name], value, places=6, msg=name)
                bound = _percentile_times(raw.astype(float), method.time_grid, np.array([0.2]))[:, 0]
                self.assertAlmostEqual(result.metrics["raw_mean_lower_bound"], bound.mean(), places=6)
                before = survival_metrics(truth[:, 0], truth[:, 1], bound, raw, method.time_grid, ["ibs", "miscoverage_upper"])
                self.assertAlmostEqual(result.metrics["raw_ibs"], before["ibs"], places=6)
                self.assertAlmostEqual(result.metrics["raw_miscoverage_upper"], before["miscoverage_upper"])
                self.assertEqual(result.metadata["n_calibration"], 120)
                self.assertEqual(result.metadata["n_test"], 120)
                self.assertAlmostEqual(result.metadata["test_censored_fraction"], 1 - truth[:, 1].mean())

    def test_a_cached_checkpoint_is_reused_across_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run(evaluation(), Path(directory))
            self.assertEqual(first.status, "success", first.metadata)
            with np.load(first.artifact) as saved:
                self.assertEqual(len(saved["y_lower"]), 120)
                self.assertIn("raw_y_lower", saved.files)
            with patch.object(preparation, "train_model", side_effect=AssertionError("retrained")):
                second = run(evaluation(alpha=0.4), Path(directory))
            self.assertEqual(second.status, "success", second.metadata)
            self.assertGreater(second.metrics["mean_lower_bound"], first.metrics["mean_lower_bound"])
            self.assertEqual(second.metrics["raw_ibs"], first.metrics["raw_ibs"])
        uncached = run(evaluation())
        self.assertAlmostEqual(uncached.metrics["mean_lower_bound"], first.metrics["mean_lower_bound"], places=4)

    def test_only_the_requested_metrics(self):
        result = run(evaluation(metrics=["miscoverage_ipcw", "raw_concordance"]))
        self.assertEqual(sorted(result.metrics), ["miscoverage_ipcw", "raw_concordance"])

    def test_bad_configuration(self):
        cases = (
            (evaluation(options={"calibration_kwargs": {}, "extra": 1}), "unsupported method options"),
            (evaluation(options={"calibration_kwargs": {}, "km_data": "test"}), "km_data"),
            (evaluation(metrics=["set_size"]), "unknown survival metrics"),
            (evaluation(feedback="immediate"), "feedback"),
        )
        for item, message in cases:
            with self.subTest(message=message):
                with patch.object(preparation, "train_model", side_effect=AssertionError("trained")):
                    result = run(item)
                self.assertEqual(result.status, "failed")
                self.assertIn(message, str(result.metadata))


class TestDRCOSARC(unittest.TestCase):
    def item(self, cutoff="adaptive", alpha=0.2):
        params = dict(evaluation(alpha=alpha).params)
        params["method"] = {"class": DRCOSARC, "params": {"alpha": alpha, "cutoff": cutoff, "grid_points": 100},
                            "options": {"calibration_kwargs": {}}}
        return Evaluation(params)

    def test_the_censoring_model_sees_flipped_events(self):
        data = Dataset(20)
        builder = SampleBuilder(Task.input_schema, Task.output_schema)
        builder.fit(data.samples, split=PatientSplit(ratios=[0.5, 0.25, 0.25], seed=0))
        samples = create_sample_dataset(data.samples, Task.input_schema, Task.output_schema,
                                        input_processors=builder.input_processors,
                                        output_processors=builder.output_processors)
        torch.manual_seed(0)
        wrapped = CensoringModel(samples, base=SurvivalMDN, base_params={"hidden_dim": 8}).eval()
        batch = next(iter(get_dataloader(samples, 20, shuffle=False)))
        arguments = {k: batch[k] for k in ("features", "duration", "event")}
        out = wrapped(**dict(arguments))
        flipped = wrapped.inner(**{**arguments, "event": 1 - arguments["event"]})
        self.assertEqual(out["loss"].item(), flipped["loss"].item())
        self.assertNotEqual(out["loss"].item(), wrapped.inner(**arguments)["loss"].item())
        np.testing.assert_array_equal(wrapped.time_grid.numpy(), wrapped.inner.time_grid.numpy())
        np.testing.assert_array_equal(arguments["event"].numpy(), batch["event"].numpy())

    def test_equals_the_method_with_two_models_trained_directly(self):
        for cutoff in ("adaptive", "fixed"):
            with self.subTest(cutoff=cutoff):
                item = self.item(cutoff)
                result = run(item)
                self.assertEqual(result.status, "success", result.metadata)
                with _seeded(2):
                    _, splits, model = preparation.prepare_evaluation(item, required=("train", "calibration", "test"))
                    params = dict(item.params)
                    params["model"] = {**params["model"], "class": CensoringModel,
                                       "params": {"base": SurvivalMDN, "base_params": dict(item.params["model"]["params"])}}
                    _, _, censoring = preparation.prepare_evaluation(Evaluation(params), required=("train",))
                    method = DRCOSARC(model, censoring, alpha=0.2, cutoff=cutoff, grid_points=100)
                    method.calibrate(splits["calibration"], splits["train"])
                    batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
                    with torch.no_grad():
                        out = method(**{k: batch[k] for k in ("features", "duration", "event")})
                self.assertAlmostEqual(result.metrics["mean_lower_bound"], float(out["y_lower"].mean()), places=5)
                self.assertAlmostEqual(result.metrics["concordance"], result.metrics["raw_concordance"])
                self.assertLessEqual(result.metrics["mean_lower_bound"], result.metrics["raw_mean_lower_bound"] + 1e-6)

    def test_the_censoring_model_has_the_suites_architecture(self):
        built = []
        original = DRCOSARC.__init__

        def record(self, model, censoring_model, **kwargs):
            built.append((model, censoring_model))
            original(self, model, censoring_model, **kwargs)

        with patch.object(DRCOSARC, "__init__", record):
            result = run(self.item())
        self.assertEqual(result.status, "success", result.metadata)
        survival, censoring = built[0]
        self.assertIsInstance(censoring, CensoringModel)
        self.assertEqual(
            [tuple(p.shape) for p in censoring.inner.parameters()],
            [tuple(p.shape) for p in survival.parameters()],
        )
        # trained on its own target, not a copy of the survival model
        self.assertFalse(all(
            torch.equal(a, b) for a, b in zip(censoring.inner.parameters(), survival.parameters())
        ))

    def test_both_checkpoints_are_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run(self.item(), Path(directory))
            self.assertEqual(first.status, "success", first.metadata)
            checkpoints = [p for p in (Path(directory) / "cpbench/checkpoints").iterdir() if p.is_dir()]
            self.assertEqual(len(checkpoints), 2)
            with np.load(first.artifact) as saved:
                self.assertNotIn("y_quantiles", saved.files)
            with patch.object(preparation, "train_model", side_effect=AssertionError("retrained")):
                second = run(self.item(alpha=0.4), Path(directory))
            self.assertEqual(second.status, "success", second.metadata)


class TestRedraws(unittest.TestCase):
    def test_a_suite_with_redraws_trains_once(self):
        spec = parse_suite(document(
            seeds=[2], alphas=[0.2], metrics=["miscoverage_ipcw", "mean_lower_bound"],
            split={"ratios": [0.4, 0.2, 0.4]},
            redraws={"count": 2, "calibration_fraction": 0.5},
            methods=[{"name": "csd", "class": "pyhealth.calib.predictioninterval.ConformalizedSurvivalDistribution",
                      "params": {"repeats": 20}}],
        ))
        runs = expand(spec, dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2)
        self.assertEqual([r.evaluation.params["method"]["params"]["random_state"] for r in runs], [20000, 20001])
        items = []
        for r in runs:
            params = dict(r.evaluation.params)
            params["dataset"], params["task"] = {"class": Dataset, "params": {}}, {"class": Task, "params": {}}
            params["model"] = evaluation().params["model"]
            items.append(Evaluation(params))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(preparation, "train_model", wraps=preparation.train_model) as training:
                results = [run(item, Path(directory)) for item in items]
        self.assertEqual([r.status for r in results], ["success"] * 2, [r.metadata for r in results])
        self.assertEqual(training.call_count, 1)
        self.assertNotEqual(results[0].metrics["mean_lower_bound"], results[1].metrics["mean_lower_bound"])


if __name__ == "__main__":
    unittest.main()
