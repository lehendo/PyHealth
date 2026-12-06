"""Subgroup reliability metrics: worst-group miscoverage for any method."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import fixed_calibration
from pyhealth.benchmarks.cpbench.shared.subgroups import subgroup_summary
from pyhealth.calib.predictionset import BaseConformal, GroupConditionalConformal
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP

METRICS = ["accuracy", "miscoverage_overall_ps", "set_size"]
SUBGROUP_METRICS = (
    "worst_subgroup_miscoverage", "subgroup_miscoverage_gap", "n_subgroups",
    "smallest_subgroup_size",
)


class TestSummary(unittest.TestCase):
    def test_hand_computed_example(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        sets = np.array(
            [[1, 0], [1, 0], [1, 1], [0, 1], [1, 1], [0, 1]], dtype=bool
        )
        groups = np.array(["a", "a", "b", "b", "c", "c"])
        metrics, details = subgroup_summary(y, sets, groups)
        # a: rows 0,1 -> covered, missed (0.5); b: both covered (0.0); c: covered, missed (0.5)
        self.assertEqual(details["subgroup_miscoverage"], {"a": 0.5, "b": 0.0, "c": 0.5})
        self.assertEqual(details["subgroup_size"], {"a": 2, "b": 2, "c": 2})
        self.assertEqual(metrics["worst_subgroup_miscoverage"], 0.5)
        self.assertEqual(metrics["subgroup_miscoverage_gap"], 0.5)
        self.assertEqual(metrics["n_subgroups"], 3.0)
        self.assertEqual(metrics["smallest_subgroup_size"], 2.0)

    def test_one_group_has_no_gap(self):
        y = np.array([0, 1])
        sets = np.array([[1, 0], [1, 0]], dtype=bool)
        metrics, _ = subgroup_summary(y, sets, np.array([7, 7]))
        self.assertEqual(metrics["worst_subgroup_miscoverage"], 0.5)
        self.assertEqual(metrics["subgroup_miscoverage_gap"], 0.0)
        self.assertEqual(metrics["n_subgroups"], 1.0)

    def test_numeric_groups_are_keyed_by_their_string(self):
        _, details = subgroup_summary(
            np.array([0, 0]), np.array([[1, 0], [0, 1]], dtype=bool), np.array([1, 2])
        )
        self.assertEqual(set(details["subgroup_miscoverage"]), {"1", "2"})

    def test_sizes_count_rows_unevenly(self):
        y = np.zeros(5, dtype=int)
        sets = np.array([[1, 0]] * 5, dtype=bool)
        metrics, details = subgroup_summary(y, sets, np.array(["x", "x", "x", "y", "y"]))
        self.assertEqual(details["subgroup_size"], {"x": 3, "y": 2})
        self.assertEqual(metrics["smallest_subgroup_size"], 2.0)

    def test_bad_inputs_are_rejected(self):
        y, sets, groups = np.array([0, 1]), np.ones((2, 2), dtype=bool), np.array(["a", "b"])
        for args in (
            (y, sets[:1], groups),
            (y, sets, groups[:1]),
            (np.array([0, 5]), sets, groups),
            (np.array([-1, 0]), sets, groups),
            (np.array([], dtype=int), sets[:0], groups[:0]),
            (y, sets[:, 0], groups),
        ):
            with self.subTest(shapes=[np.shape(a) for a in args]):
                with self.assertRaises(ValueError):
                    subgroup_summary(*args)


def evaluation(method_class=BaseConformal, params=None, options=None, *, hard=1, sizes=(300, 300, 300)):
    dataset = {
        "seed": 5, "mode": "multiclass", "groups": 3,
        "n_train": sizes[0], "n_calibration": sizes[1], "n_test": sizes[2],
    }
    if hard is not None:
        dataset["hard_group"] = hard
    return Evaluation(
        {
            "dataset": {"class": SyntheticDataset, "params": dataset},
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 3},
            },
            "method": {
                "class": method_class,
                "params": params or {"alpha": 0.2, "random_state": 17},
                "options": {"calibration_kwargs": {}, **(options or {})},
            },
            "metrics": METRICS,
            "protocol": {
                "split": {"class": PatientSplit, "params": {"ratios": [0.2, 0.4, 0.4], "seed": 5}},
                "seed": 17, "batch_size": 32, "device": "cpu",
                "order": "dataset", "feedback": "none",
            },
        }
    )


def run(ev, cache=None):
    return CPBench().evaluate([ev], cache_dir=cache)[ev]


class TestFixedCalibrationOption(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)

    def test_the_option_adds_subgroup_metrics_and_details(self):
        result = run(evaluation(options={"subgroup_key": "group"}))
        self.assertEqual(result.status, "success", result.metadata)
        for name in SUBGROUP_METRICS:
            self.assertIn(name, result.metrics)
        self.assertEqual(result.metadata["subgroup_key"], "group")
        self.assertEqual(set(result.metadata["subgroup_miscoverage"]), {"g0", "g1", "g2"})
        self.assertEqual(result.metrics["n_subgroups"], 3.0)

    def test_without_the_option_nothing_is_added(self):
        result = run(evaluation())
        self.assertEqual(set(result.metrics) & set(SUBGROUP_METRICS), set())
        self.assertNotIn("subgroup_key", result.metadata)

    def test_metrics_equal_a_hand_computation_from_the_saved_predictions(self):
        result = run(evaluation(options={"subgroup_key": "group"}), self.cache)
        with np.load(result.artifact) as saved:
            arrays = {name: saved[name] for name in saved.files}
        metrics, details = subgroup_summary(
            arrays["y_true"], arrays["y_predset"], arrays["batch:group"]
        )
        for name, value in metrics.items():
            self.assertEqual(float(result.metrics[name]), value, name)
        self.assertEqual(result.metadata["subgroup_miscoverage"], details["subgroup_miscoverage"])
        self.assertEqual(sum(details["subgroup_size"].values()), len(arrays["y_true"]))

    def test_cached_and_fresh_runs_agree(self):
        fresh = run(evaluation(options={"subgroup_key": "group"}))
        first = run(evaluation(options={"subgroup_key": "group"}), self.cache)
        second = run(evaluation(options={"subgroup_key": "group"}), self.cache)
        for other in (first, second):
            self.assertEqual(other.status, "success", other.metadata)
            for name in SUBGROUP_METRICS:
                self.assertEqual(float(other.metrics[name]), float(fresh.metrics[name]), name)

    def test_the_worst_group_exposes_what_the_marginal_number_hides(self):
        result = run(evaluation(options={"subgroup_key": "group"}))
        worst = float(result.metrics["worst_subgroup_miscoverage"])
        overall = float(result.metrics["miscoverage_overall_ps"])
        self.assertGreater(worst, overall + 0.1)
        self.assertEqual(
            max(result.metadata["subgroup_miscoverage"].values()), worst
        )
        self.assertEqual(result.metadata["subgroup_miscoverage"]["g1"], worst)

    def test_a_missing_field_fails_and_names_it(self):
        result = run(evaluation(hard=None, options={"subgroup_key": "site"}))
        self.assertEqual(result.status, "failed")
        self.assertIn("no field 'site'", str(result.metadata))

    def test_it_combines_with_per_class_alpha(self):
        result = run(
            evaluation(options={"subgroup_key": "group", "per_class_alpha": True})
        )
        self.assertEqual(result.status, "success", result.metadata)
        self.assertIn("worst_subgroup_miscoverage", result.metrics)

    def test_the_subgroup_field_is_requested_for_the_test_split_only(self):
        outputs = fixed_calibration.required_model_outputs(
            evaluation(options={"subgroup_key": "group"})
        )
        self.assertIn("batch:group", outputs["test"])
        self.assertNotIn("batch:group", outputs["calibration"])
        plain = fixed_calibration.required_model_outputs(evaluation())
        self.assertNotIn("batch:group", plain["test"])


class TestGroupConditionalAdapter(unittest.TestCase):
    def test_it_reports_subgroup_metrics_for_its_own_group_field(self):
        result = run(
            evaluation(
                GroupConditionalConformal,
                {"alpha": 0.2, "group_key": "group", "random_state": 17},
            )
        )
        self.assertEqual(result.status, "success", result.metadata)
        for name in SUBGROUP_METRICS:
            self.assertIn(name, result.metrics)
        self.assertEqual(set(result.metadata["subgroup_size"]), {"g0", "g1", "g2"})

    def test_group_conditional_calibration_has_a_smaller_worst_group_than_marginal(self):
        marginal = run(evaluation(options={"subgroup_key": "group"}))
        grouped = run(
            evaluation(
                GroupConditionalConformal,
                {"alpha": 0.2, "group_key": "group", "random_state": 17},
            )
        )
        self.assertLess(
            float(grouped.metrics["worst_subgroup_miscoverage"]),
            float(marginal.metrics["worst_subgroup_miscoverage"]) - 0.1,
        )


if __name__ == "__main__":
    unittest.main()
