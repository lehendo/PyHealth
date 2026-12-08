"""Regression interval methods through CPBench."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters.regression import interval_metrics
from pyhealth.calib.predictioninterval import (
    ConformalizedQuantileRegressor,
    NormalizedResidualRegressor,
    SplitConformalRegressor,
)
from pyhealth.datasets import PatientSplit, SampleBuilder, create_sample_dataset
from pyhealth.models import MLP
from pyhealth.tasks import BaseTask

METRICS = ["miscoverage_overall_ps", "interval_width", "median_interval_width", "mae"]


class Dataset:
    """y = 1000 + 50 * x0 + noise, so units differ a lot from the normalized scale."""

    def __init__(self, n=300, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 3))
        y = 1000.0 + 50.0 * x[:, 0] + 10.0 * rng.normal(size=n)
        self.samples = [
            {"patient_id": f"p{i}", "x": x[i].tolist(), "label": float(y[i])} for i in range(n)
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
    task_name = "regression_test"
    input_schema = {"x": "tensor"}
    output_schema = {"label": ("regression", {"normalization": "minmax"})}

    def __call__(self, patient):
        return []


def evaluation(method=SplitConformalRegressor, alpha=0.2, metrics=METRICS, redraw=None, tune=None, ratios=(0.5, 0.3, 0.2)):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": list(ratios), "seed": 1}},
        "seed": 1, "batch_size": 32, "device": "cpu", "order": "dataset", "feedback": "none",
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
    options = {"calibration_kwargs": {}}
    if tune:
        options["tune"] = tune
    return Evaluation({
        "dataset": {"class": Dataset, "params": {}},
        "task": {"class": Task, "params": {}},
        "model": {"class": MLP, "params": {"embedding_dim": 16, "hidden_dim": 16}, "training": {"epochs": 25}},
        "method": {"class": method, "params": {"alpha": alpha}, "options": options},
        "metrics": list(metrics),
        "protocol": protocol,
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestOneFitPerModel(unittest.TestCase):
    def counted(self, method, items, cache):
        calls = []
        original = method._fit

        def record(predictor, *args):
            calls.append((predictor.alpha, predictor.random_state))
            return original(predictor, *args)

        with patch.object(method, "_fit", record):
            results = [run(item, cache) for item in items]
        self.assertEqual({r.status for r in results}, {"success"}, [r.metadata for r in results])
        return calls, results

    def items(self, method):
        out = []
        for alpha in (0.2, 0.3):
            for draw in (0, 1):
                item = evaluation(method, alpha=alpha, redraw=draw, ratios=(0.5, 0.5))
                params = dict(item.params)
                params["method"] = {**params["method"], "params": {"alpha": alpha, "random_state": 10 + draw}}
                out.append(Evaluation(params))
        return out

    def test_the_forest_is_fitted_once_for_all_levels_and_redraws(self):
        with tempfile.TemporaryDirectory() as directory:
            calls, cached = self.counted(
                NormalizedResidualRegressor, self.items(NormalizedResidualRegressor), Path(directory)
            )
            self.assertEqual(calls, [(0.2, 1)])  # seeded with the training seed
            self.assertEqual(len(list(Path(directory).glob("cpbench/helpers/*/*.pkl"))), 1)  # one helper
        fresh = [run(item) for item in self.items(NormalizedResidualRegressor)]
        calls, uncached = self.counted(
            NormalizedResidualRegressor, self.items(NormalizedResidualRegressor), None
        )
        self.assertEqual([seed for _, seed in calls], [1, 1, 1, 1])
        for a, b, c in zip(cached, uncached, fresh):
            for name in METRICS:
                self.assertAlmostEqual(a.metrics[name], b.metrics[name], places=4)
                self.assertAlmostEqual(b.metrics[name], c.metrics[name], places=4)
        self.assertNotEqual(cached[0].metrics["interval_width"], cached[2].metrics["interval_width"])

    def test_quantile_regressors_are_fitted_once_per_level(self):
        with tempfile.TemporaryDirectory() as directory:
            calls, _ = self.counted(
                ConformalizedQuantileRegressor, self.items(ConformalizedQuantileRegressor), Path(directory)
            )
        self.assertEqual(calls, [(0.2, 1), (0.3, 1)])

    def test_a_retrained_model_gets_a_new_helper(self):
        import shutil

        with tempfile.TemporaryDirectory() as directory:
            item = self.items(NormalizedResidualRegressor)[0]
            self.counted(NormalizedResidualRegressor, [item], Path(directory))
            (checkpoint,) = [p for p in Path(directory).glob("cpbench/checkpoints/*") if p.is_dir()]
            weights = bytearray((checkpoint / "model.ckpt").read_bytes())
            shutil.rmtree(checkpoint)
            params = dict(item.params)
            params["model"] = {**params["model"], "training": {"epochs": 3}}
            calls, _ = self.counted(NormalizedResidualRegressor, [Evaluation(params)], Path(directory))
            self.assertEqual(len(calls), 1)
            # same recipe, different weights on disk
            (other,) = [p for p in Path(directory).glob("cpbench/checkpoints/*") if p.is_dir()]
            (other / "model.ckpt").write_bytes((other / "model.ckpt").read_bytes() + b" ")
            helpers = len(list(Path(directory).glob("cpbench/helpers/*/*.pkl")))
            del weights
            calls, _ = self.counted(NormalizedResidualRegressor, [Evaluation(params)], Path(directory))
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(list(Path(directory).glob("cpbench/helpers/*/*.pkl"))), helpers + 1)


class TestIntervalMetrics(unittest.TestCase):
    TRUTH = [7.0, 2.0, 10.0, 4.0]  # the first lies above its interval, the second below
    POINT = [1.0, 5.0, 4.0, 4.0]  # errors of both signs
    BOUNDS = [[0.0, 1.0], [3.0, 5.0], [8.0, 20.0], [5.0, 4.0]]  # the last one is crossed

    def test_hand_computed_values(self):
        out = interval_metrics(self.TRUTH, self.POINT, self.BOUNDS,
                               ["miscoverage_overall_ps", "interval_width", "set_size", "median_interval_width", "mae"])
        self.assertAlmostEqual(out["miscoverage_overall_ps"], 0.75)  # rows 1, 2 and 4
        self.assertAlmostEqual(out["interval_width"], (1 + 2 + 12 + 0) / 4)
        self.assertEqual(out["set_size"], out["interval_width"])
        self.assertAlmostEqual(out["median_interval_width"], 1.5)
        self.assertAlmostEqual(out["mae"], (6 + 3 + 6 + 0) / 4)

    def test_unknown_metric(self):
        with self.assertRaisesRegex(ValueError, "unknown interval metrics"):
            interval_metrics(self.TRUTH, self.POINT, self.BOUNDS, ["accuracy"])


class TestAdapter(unittest.TestCase):
    def check(self, result):
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual((result.metadata["n_calibration"], result.metadata["n_test"]), (90, 60))
        # original units: noise has sd 10, so widths are tens, not fractions of one
        self.assertGreater(result.metrics["interval_width"], 15)
        self.assertLess(result.metrics["mae"], 40)
        self.assertLess(result.metrics["miscoverage_overall_ps"], 0.4)

    def test_every_method_runs_in_original_units_cached_and_not(self):
        for method in (SplitConformalRegressor, NormalizedResidualRegressor, ConformalizedQuantileRegressor):
            with self.subTest(method=method.__name__), tempfile.TemporaryDirectory() as directory:
                direct = run(evaluation(method))
                cached = run(evaluation(method), Path(directory))
                again = run(evaluation(method, alpha=0.1), Path(directory))  # reuses cached outputs
                self.check(direct)
                self.check(cached)
                self.assertEqual(again.status, "success", again.metadata)
                for name in METRICS:
                    self.assertAlmostEqual(cached.metrics[name], direct.metrics[name], delta=1e-3, msg=name)
                if method is SplitConformalRegressor:  # a smaller alpha widens every interval
                    self.assertGreater(again.metrics["interval_width"], cached.metrics["interval_width"])

    def test_saved_values_are_in_original_units(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run(evaluation(), Path(directory))
            self.assertEqual(result.status, "success", result.metadata)
            with np.load(result.artifact) as saved:
                values = {name: saved[name] for name in ("y_true", "y_prob", "y_interval")}
        for name, array in values.items():  # labels are around 1000, normalized they are in [0, 1]
            self.assertAlmostEqual(float(array.mean()), 1000.0, delta=40, msg=name)

    def test_helper_fits_on_training_and_calibrates_on_calibration(self):
        sizes = {}
        method = NormalizedResidualRegressor
        original_fit, original_calibrate = method.fit, method.calibrate

        def fit(predictor, dataset):
            sizes["fit"] = len(dataset)
            return original_fit(predictor, dataset)

        def calibrate(predictor, dataset):
            sizes["calibrate"] = len(dataset)
            return original_calibrate(predictor, dataset)

        with patch.object(method, "fit", fit), patch.object(method, "calibrate", calibrate):
            result = run(evaluation(method))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sizes, {"fit": 150, "calibrate": 90})  # of 300 patients: 50% and 30%

    def test_redraws_and_tuning(self):
        with tempfile.TemporaryDirectory() as directory:
            results = [run(evaluation(redraw=i, ratios=(0.5, 0.5)), Path(directory)) for i in range(2)]
            checkpoints = [p for p in (Path(directory) / "cpbench" / "checkpoints").iterdir() if p.is_dir()]
        for result in results:
            self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(len(checkpoints), 1)
        tuned = run(evaluation(NormalizedResidualRegressor, tune={"floor": [0.1, 5.0]}, redraw=0, ratios=(0.4, 0.2, 0.4)))
        self.assertEqual(tuned.status, "success", tuned.metadata)
        self.assertIn(tuned.metadata["tuned_params"]["floor"], (0.1, 5.0))

    def test_a_classification_metric_fails(self):
        result = run(evaluation(metrics=["accuracy"]))
        self.assertEqual(result.status, "failed")
        self.assertIn("unknown interval metrics", str(result.metadata))


if __name__ == "__main__":
    unittest.main()
