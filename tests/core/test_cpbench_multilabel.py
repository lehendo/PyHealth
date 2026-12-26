"""Multilabel set predictors through CPBench."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_sets,
)
from pyhealth.benchmarks.cpbench.shared.set_metrics import multilabel_set_metrics
from pyhealth.calib.predictionset import ConformalRiskControl, FavMac, LearnThenTest
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP

METRICS = ["set_size", "miscoverage_overall_ps", "false_negative_rate", "false_discovery_rate", "empty_rate"]


def evaluation(loss="fnr", alpha=0.2, *, mode="multilabel", redraw=None, options=None, ratios=(0.4, 0.4, 0.2)):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": list(ratios), "seed": 3}},
        "seed": 3, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": "none",
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
    return Evaluation({
        "dataset": {"class": SyntheticDataset, "params": {"seed": 5, "mode": mode}},
        "task": {"class": SyntheticTask, "params": {"mode": mode}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 3}},
        "method": {"class": ConformalRiskControl, "params": {"alpha": alpha, "loss": loss},
                   "options": {"calibration_kwargs": {}} if options is None else options},
        "metrics": list(METRICS),
        "protocol": protocol,
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestMultilabelMetrics(unittest.TestCase):
    # true labels, predicted set; chosen so that plausible mistakes give other numbers
    TRUTH = [[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]]
    SETS = [[1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]]

    def test_hand_computed_values(self):
        out = multilabel_set_metrics(self.TRUTH, self.SETS, ["false_negative_rate", "false_discovery_rate", "empty_rate"])
        self.assertAlmostEqual(out["false_negative_rate"], (2 / 3 + 1.0 + 0.0 + 0.0 + 1.0) / 5)
        self.assertAlmostEqual(out["false_discovery_rate"], (1 / 2 + 0.0 + 1.0 + 3 / 4 + 0.0) / 5)
        self.assertAlmostEqual(out["empty_rate"], 2 / 5)

    def test_unknown_name(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            multilabel_set_metrics(self.TRUTH, self.SETS, ["recall"])


class TestFavMacMetrics(unittest.TestCase):
    def item(self, metrics):
        params = dict(evaluation().params)
        params["method"] = {"class": FavMac, "params": {"target_cost": 1.0},
                            "options": {"calibration_kwargs": {}}}
        params["metrics"] = list(metrics)
        return Evaluation(params)

    def test_favmac_reports_the_set_metrics_of_the_other_multilabel_methods(self):
        extra = ["false_negative_rate", "false_discovery_rate", "empty_rate"]
        with tempfile.TemporaryDirectory() as directory:
            result = run(self.item(["set_size"] + extra), Path(directory))
            self.assertEqual(result.status, "success", result.metadata)
            with np.load(result.artifact) as saved:
                expected = multilabel_set_metrics(saved["y_true"], saved["y_predset"], extra)
                size = saved["y_predset"].sum(1).mean()
        for name in extra:
            self.assertAlmostEqual(result.metrics[name], expected[name], msg=name)
        self.assertAlmostEqual(result.metrics["set_size"], size)

    def test_only_native_or_only_set_metrics(self):
        for metrics in (["set_size"], ["empty_rate"]):
            with self.subTest(metrics=metrics):
                result = run(self.item(metrics))
                self.assertEqual(result.status, "success", result.metadata)
                self.assertEqual(sorted(result.metrics), metrics)


class TestAdapter(unittest.TestCase):
    def test_results_equal_calling_the_method_directly(self):
        item = evaluation()
        result = run(item)
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sorted(result.metrics), sorted(METRICS))

        from pyhealth.benchmarks.cpbench.benchmark import _seeded

        with _seeded(3):
            params, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            method = ConformalRiskControl(model, alpha=0.2, loss="fnr")
            method.calibrate(splits["calibration"])
            method.eval()
            direct = predict_classification_sets(method, model, splits["test"], 16)
        expected = multilabel_set_metrics(
            direct["y_true"], direct["y_predset"], ["false_negative_rate", "false_discovery_rate", "empty_rate"]
        )
        for name, value in expected.items():
            self.assertAlmostEqual(result.metrics[name], value, msg=name)

    def test_cached_run_agrees_and_saves_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = run(evaluation(), Path(directory))
            self.assertEqual(cached.status, "success", cached.metadata)
            self.assertTrue(Path(cached.artifact).exists())
        direct = run(evaluation())
        for name in METRICS:
            self.assertAlmostEqual(float(cached.metrics[name]), float(direct.metrics[name]), msg=name)

    def test_redraws_train_once(self):
        with tempfile.TemporaryDirectory() as directory:
            results = [run(evaluation(redraw=i, ratios=(0.4, 0.6)), Path(directory)) for i in range(2)]
            checkpoints = [p for p in (Path(directory) / "cpbench" / "checkpoints").iterdir() if p.is_dir()]
        for result in results:
            self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(len(checkpoints), 1)

    def test_split_sizes_are_recorded_only_for_a_coverage_target(self):
        fnr, coverage = run(evaluation("fnr")), run(evaluation("miscoverage"))
        self.assertNotIn("n_calibration", fnr.metadata)
        self.assertEqual((coverage.metadata["n_calibration"], coverage.metadata["n_test"]), (60, 30))
        self.assertLessEqual(coverage.metrics["miscoverage_overall_ps"], fnr.metrics["miscoverage_overall_ps"] + 1e-12)

    def test_learn_then_test_runs_with_its_own_parameters(self):
        for risk in ("fnr", "fdr"):
            with self.subTest(risk=risk):
                params = copy.deepcopy(dict(evaluation().params))
                params["method"] = {
                    "class": LearnThenTest,
                    "params": {"alpha": 0.4, "delta": 0.2, "risk": risk},
                    "options": {"calibration_kwargs": {}},
                }
                result = run(Evaluation(params))
                self.assertEqual(result.status, "success", result.metadata)
                self.assertNotIn("n_calibration", result.metadata)
                bounded = "false_negative_rate" if risk == "fnr" else "false_discovery_rate"
                self.assertLessEqual(result.metrics[bounded], 0.55)

    def test_a_multiclass_model_fails(self):
        result = run(evaluation(mode="multiclass"))
        self.assertEqual(result.status, "failed")
        self.assertIn("this method requires a multilabel model", str(result.metadata))

    def test_unknown_options_fail(self):
        result = run(evaluation(options={"calibration_kwargs": {}, "extra": 1}))
        self.assertEqual(result.status, "failed")
        self.assertIn("unsupported method options", str(result.metadata))


if __name__ == "__main__":
    unittest.main()
