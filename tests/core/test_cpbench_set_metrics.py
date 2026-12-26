"""Conditional-coverage set metrics and the seed interval of reports."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import aggregate, expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.aggregate import flatten
from pyhealth.benchmarks.cpbench.shared.classification import (
    score_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.set_metrics import SET_METRICS, set_metrics
from tests.core.test_cpbench_redraws import BLOCKS, document, make_evaluation

#           truth, set
ROWS = [(0, [1, 0, 0]), (0, [1, 1, 0]), (0, [0, 1, 0]), (0, [1, 0, 0]),
        (1, [0, 1, 0]), (1, [0, 0, 0]), (2, [1, 1, 1]), (2, [0, 0, 1])]
Y = np.array([r[0] for r in ROWS])
SETS = np.array([r[1] for r in ROWS])


class TestSetMetrics(unittest.TestCase):
    def get(self, name, alpha=0.2, y=Y, sets=SETS):
        return set_metrics(y, sets, [name], alpha)[name]

    def test_hand_computed_values(self):
        self.assertAlmostEqual(self.get("empty_rate"), 1 / 8)
        self.assertAlmostEqual(self.get("singleton_rate"), 5 / 8)
        self.assertAlmostEqual(self.get("singleton_accuracy"), 4 / 5)  # the third row is wrong
        # per-class coverage: class 0 3/4, class 1 1/2, class 2 1
        self.assertAlmostEqual(self.get("worst_class_coverage"), 0.5)
        self.assertAlmostEqual(self.get("class_coverage_gap"), (0.05 + 0.3 + 0.2) / 3)
        # by size: 0 -> 0.0, 1 -> 4/5, 2 -> 1.0, 3 -> 1.0, target 0.8
        self.assertAlmostEqual(self.get("size_stratified_coverage_violation"), 0.8)

    def test_per_class_levels(self):
        levels = [0.25, 0.5, 0.1]
        self.assertAlmostEqual(self.get("class_coverage_gap", levels), (0.0 + 0.0 + 0.1) / 3)
        with self.assertRaisesRegex(ValueError, "one level per class"):
            self.get("class_coverage_gap", [0.1, 0.2])

    def test_per_class_targets_follow_the_class_not_its_position(self):
        y = np.array([0, 2, 2])  # class 1 is absent
        sets = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 0]])
        # class 0 covers 1.0 against 0.9, class 2 covers 0.5 against 0.5
        self.assertAlmostEqual(self.get("class_coverage_gap", [0.1, 0.3, 0.5], y, sets), 0.05)

    def test_classes_absent_from_the_test_set_are_ignored(self):
        y, sets = np.array([0, 0]), np.array([[1, 0, 0], [0, 1, 0]])
        self.assertAlmostEqual(self.get("worst_class_coverage", y=y, sets=sets), 0.5)
        self.assertAlmostEqual(self.get("class_coverage_gap", y=y, sets=sets), 0.3)

    def test_undefined_values_are_nan(self):
        both = np.array([[1, 1], [1, 1]])
        self.assertTrue(np.isnan(self.get("singleton_accuracy", y=np.array([0, 1]), sets=both)))
        self.assertTrue(np.isnan(self.get("class_coverage_gap", None)))
        self.assertTrue(np.isnan(self.get("size_stratified_coverage_violation", None)))

    def test_many_classes_use_size_groups(self):
        k = 12
        sets = np.zeros((4, k), dtype=int)
        sets[0, :0] = 1            # size 0, misses
        sets[1, :1] = 1            # size 1, covers class 0
        sets[2, :2] = 1            # size 2, covers
        sets[3, :3] = 1            # size 3, covers
        y = np.zeros(4, dtype=int)
        # sizes 0-1 are one group (coverage 1/2), 2-3 another (1.0); target 0.9
        self.assertAlmostEqual(self.get("size_stratified_coverage_violation", 0.1, y, sets), 0.4)

    def test_unknown_names_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            set_metrics(Y, SETS, ["nope"])


class TestScoring(unittest.TestCase):
    def predictions(self):
        probs = np.full((len(Y), 3), 1 / 3)
        return {"y_true": Y, "y_prob": probs, "y_predset": SETS}

    def test_native_and_set_metrics_together(self):
        result = score_multiclass_predictions(
            self.predictions(), ["accuracy", "empty_rate", "class_coverage_gap"], {0: 0, 1: 1, 2: 2}, alpha=0.2
        )
        self.assertEqual(sorted(result.metrics), ["accuracy", "class_coverage_gap", "empty_rate"])

    def test_only_set_metrics(self):
        result = score_multiclass_predictions(self.predictions(), ["singleton_rate"], {0: 0, 1: 1, 2: 2})
        self.assertEqual(list(result.metrics), ["singleton_rate"])

    def test_every_adapter_run_passes_its_alpha(self):
        params = dict(make_evaluation(0).params)
        params["metrics"] = list(SET_METRICS) + ["ECE"]
        evaluation = Evaluation(params)
        with tempfile.TemporaryDirectory() as directory:
            result = CPBench().evaluate([evaluation], cache_dir=Path(directory))[evaluation]
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sorted(result.metrics), sorted(params["metrics"]))
        self.assertFalse(np.isnan(result.metrics["class_coverage_gap"]))  # alpha reached the metric


class TestSeedInterval(unittest.TestCase):
    def test_ci95_is_the_t_interval_over_seeds(self):
        runs = expand(parse_suite(document(seeds=[1, 2, 3], metrics=["set_size"])), dataset_blocks=BLOCKS)
        values = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0]  # seed means 1, 2, 4
        row = aggregate(runs, {r.evaluation: Result("success", {"set_size": v}) for r, v in zip(runs, values)})[0]
        expected = student_t.ppf(0.975, 2) * np.std([1.0, 2.0, 4.0], ddof=1) / np.sqrt(3)
        self.assertAlmostEqual(row["metrics"]["set_size"]["ci95"], expected)
        self.assertAlmostEqual(flatten([row])[0]["set_size_ci95"], expected)

    def test_one_seed_has_no_interval(self):
        runs = expand(parse_suite(document(seeds=[1], metrics=["set_size"])), dataset_blocks=BLOCKS)
        row = aggregate(runs, {r.evaluation: Result("success", {"set_size": 1.0}) for r in runs})[0]
        self.assertTrue(np.isnan(row["metrics"]["set_size"]["ci95"]))


if __name__ == "__main__":
    unittest.main()
