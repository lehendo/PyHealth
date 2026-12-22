"""Class-conditional calibration through the harness: the per_class_alpha option."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared.classification import per_class_alpha
from pyhealth.calib.predictionset import LABEL
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP

BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {"seed": 5, "mode": "multiclass"}}}


def evaluation(alpha=0.2, options=None, mode="multiclass", sizes=(150, 300, 300)):
    return Evaluation(
        {
            "dataset": {
                "class": SyntheticDataset,
                "params": {
                    "seed": 5, "mode": mode,
                    "n_train": sizes[0], "n_calibration": sizes[1], "n_test": sizes[2],
                },
            },
            "task": {"class": SyntheticTask, "params": {"mode": mode}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 2},
            },
            "method": {
                "class": LABEL,
                "params": {"alpha": alpha},
                "options": {"calibration_kwargs": {}, **(options or {})},
            },
            "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
            "protocol": {
                "split": {"class": PatientSplit, "params": {"ratios": [0.2, 0.4, 0.4], "seed": 5}},
                "seed": 17,
                "batch_size": 32,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        }
    )


def run(ev, cache):
    return CPBench().evaluate([ev], cache_dir=cache)[ev]


def predictions(result):
    with np.load(result.artifact) as saved:
        return {name: saved[name] for name in saved.files}


class TestHelper(unittest.TestCase):
    def test_a_scalar_becomes_one_level_per_class(self):
        self.assertEqual(per_class_alpha(0.1, 3), [0.1, 0.1, 0.1])
        self.assertEqual(per_class_alpha(np.float32(0.5), 2), [0.5, 0.5])

    def test_a_sequence_must_match_the_class_count(self):
        self.assertEqual(per_class_alpha([0.1, 0.2, 0.3], 3), [0.1, 0.2, 0.3])
        self.assertEqual(per_class_alpha(np.array([0.1, 0.2]), 2), [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "2 levels but the task has 3"):
            per_class_alpha([0.1, 0.2], 3)

    def test_bad_inputs_are_rejected(self):
        for bad in (None, True, "0.1"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "numeric alpha"):
                    per_class_alpha(bad, 3)
        with self.assertRaises(ValueError):
            per_class_alpha([[0.1, 0.2]], 2)


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)

    def test_the_option_equals_spelling_out_the_array(self):
        with_option = run(evaluation(0.2, {"per_class_alpha": True}), self.cache)
        spelled = run(evaluation([0.2, 0.2, 0.2]), self.cache)
        self.assertEqual(with_option.status, "success", with_option.metadata)
        self.assertEqual(spelled.status, "success", spelled.metadata)
        np.testing.assert_array_equal(
            predictions(with_option)["y_predset"], predictions(spelled)["y_predset"]
        )
        for name in ("accuracy", "miscoverage_overall_ps", "set_size"):
            self.assertEqual(float(with_option.metrics[name]), float(spelled.metrics[name]))

    def test_it_differs_from_marginal_calibration(self):
        marginal = run(evaluation(0.2), self.cache)
        per_class = run(evaluation(0.2, {"per_class_alpha": True}), self.cache)
        self.assertFalse(
            np.array_equal(predictions(marginal)["y_predset"], predictions(per_class)["y_predset"])
        )

    def test_every_class_is_covered_at_its_own_level(self):
        alpha = 0.2
        arrays = predictions(run(evaluation(alpha, {"per_class_alpha": True}), self.cache))
        y, sets = arrays["y_true"], arrays["y_predset"]
        for label in np.unique(y):
            covered = sets[y == label, label].mean()
            self.assertGreaterEqual(covered, 1 - alpha - 0.12, f"class {label}")

    def test_it_works_for_a_binary_task(self):
        result = run(evaluation(0.2, {"per_class_alpha": True}, mode="binary"), self.cache)
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metadata["class_labels"], [0, 1])

    def test_unknown_options_are_still_rejected(self):
        result = run(evaluation(0.2, {"bogus": True}), self.cache)
        self.assertEqual(result.status, "failed")
        self.assertIn("unsupported method options", str(result.metadata))

    def test_a_missing_alpha_is_an_error_not_a_default(self):
        ev = evaluation(0.2, {"per_class_alpha": True})
        params = ev.to_dict()
        params["method"]["params"] = {}
        result = run(Evaluation.from_dict(params), self.cache)
        self.assertEqual(result.status, "failed")
        self.assertIn("numeric alpha", str(result.metadata))


def suite_document(method):
    return {
        "name": "unit",
        "seeds": [1],
        "alphas": [0.1, 0.2],
        "metrics": ["accuracy"],
        "methods": [method],
        "datasets": [
            {
                "name": "synthetic",
                "task": {
                    "class": "examples.cpbench.synthetic_data.SyntheticTask",
                    "params": {"mode": "multiclass"},
                },
                "models": [{"name": "mlp", "class": "pyhealth.models.MLP"}],
            }
        ],
    }


class TestSuite(unittest.TestCase):
    def test_options_reach_the_evaluation(self):
        method = {
            "name": "label",
            "class": "pyhealth.calib.predictionset.LABEL",
            "options": {"per_class_alpha": True},
        }
        runs = expand(parse_suite(suite_document(method)), dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2)
        for run_ in runs:
            self.assertEqual(
                run_.evaluation.params["method"]["options"],
                {"calibration_kwargs": {}, "per_class_alpha": True},
            )

    def test_without_options_nothing_changes(self):
        method = {"name": "label", "class": "pyhealth.calib.predictionset.LABEL"}
        for run_ in expand(parse_suite(suite_document(method)), dataset_blocks=BLOCKS):
            self.assertEqual(run_.evaluation.params["method"]["options"], {"calibration_kwargs": {}})

    def test_the_same_class_with_and_without_the_option_are_distinct_methods(self):
        doc = suite_document({"name": "marginal", "class": "pyhealth.calib.predictionset.LABEL"})
        doc["methods"].append(
            {
                "name": "per_class",
                "class": "pyhealth.calib.predictionset.LABEL",
                "options": {"per_class_alpha": True},
            }
        )
        runs = expand(parse_suite(doc), dataset_blocks=BLOCKS)
        self.assertEqual(len({run_.evaluation.id for run_ in runs}), 4)

    def test_options_must_be_a_mapping(self):
        method = {"name": "label", "class": "pyhealth.calib.predictionset.LABEL", "options": [1]}
        with self.assertRaisesRegex(ValueError, "options must be a mapping"):
            parse_suite(suite_document(method))


if __name__ == "__main__":
    unittest.main()
