"""Model AUROC beside the set metrics, NaN instead of a failed run when undefined."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.shared.classification import (
    score_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.set_metrics import multilabel_set_metrics
from pyhealth.calib.predictionset import LABEL, ConformalRiskControl
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP


def score(y_true, y_prob, names=("roc_auc_weighted_ovr", "accuracy")):
    y_prob = np.asarray(y_prob, dtype=float)
    predictions = {
        "y_true": np.asarray(y_true), "y_prob": y_prob, "y_predset": np.ones_like(y_prob, dtype=bool),
    }
    vocabulary = {i: i for i in range(y_prob.shape[1])}
    return score_multiclass_predictions(predictions, list(names), vocabulary).metrics


class TestMulticlass(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.prob = rng.dirichlet(np.ones(3), size=60)
        self.truth = np.arange(60) % 3

    def test_equals_sklearn(self):
        expected = roc_auc_score(self.truth, self.prob, average="weighted", multi_class="ovr")
        self.assertAlmostEqual(score(self.truth, self.prob)["roc_auc_weighted_ovr"], expected)

    def test_a_missing_class_is_nan_and_keeps_the_other_metrics(self):
        truth = self.truth % 2
        out = score(truth, self.prob)
        self.assertTrue(math.isnan(out["roc_auc_weighted_ovr"]))
        self.assertAlmostEqual(out["accuracy"], float((self.prob.argmax(1) == truth).mean()))
        only = score(truth, self.prob, ["roc_auc_macro_ovr"])
        self.assertTrue(math.isnan(only["roc_auc_macro_ovr"]))

    def test_two_classes(self):
        prob = self.prob[:, :2] / self.prob[:, :2].sum(1, keepdims=True)
        truth = self.truth % 2
        expected = roc_auc_score(truth, prob[:, 1])
        self.assertAlmostEqual(score(truth, prob)["roc_auc_weighted_ovr"], expected)
        self.assertTrue(math.isnan(score(truth * 0, prob)["roc_auc_weighted_ovr"]))


class TestMultilabel(unittest.TestCase):
    def test_hand_computed_over_usable_labels(self):
        truth = [[1, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 1, 0]]
        prob = [[0.9, 0.5, 0.2, 0.1], [0.1, 0.5, 0.2, 0.4], [0.8, 0.5, 0.2, 0.9], [0.85, 0.5, 0.2, 0.2]]
        # label 0: positives .9,.8 against negatives .1,.85 -> 3 of 4 pairs; label 3:
        # positive .4 against .1,.9,.2 -> 2 of 3; labels 1 and 2 never vary
        out = multilabel_set_metrics(truth, np.zeros((4, 4)), ["label_auroc"], prob)
        self.assertAlmostEqual(out["label_auroc"], (0.75 + 2 / 3) / 2)

    def test_no_usable_label_and_missing_probabilities(self):
        out = multilabel_set_metrics([[1, 0], [1, 0]], [[1, 0], [1, 0]], ["label_auroc"], [[0.1, 0.2]] * 2)
        self.assertTrue(math.isnan(out["label_auroc"]))
        with self.assertRaisesRegex(ValueError, "probabilities"):
            multilabel_set_metrics([[1, 0]], [[1, 0]], ["label_auroc"])


class TestThroughTheHarness(unittest.TestCase):
    def run_one(self, method, mode, metric, cache):
        item = Evaluation({
            "dataset": {"class": SyntheticDataset, "params": {"seed": 5, "mode": mode}},
            "task": {"class": SyntheticTask, "params": {"mode": mode}},
            "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8},
                      "training": {"epochs": 2}},
            "method": {"class": method, "params": {"alpha": 0.2}},
            "metrics": [metric],
            "protocol": {
                "split": {"class": PatientSplit, "params": {"ratios": [0.4, 0.3, 0.3], "seed": 3}},
                "seed": 3, "batch_size": 16, "device": "cpu",
            },
        })
        return CPBench().evaluate([item], cache_dir=cache)[item]

    def test_multiclass_and_multilabel_runs_report_it(self):
        with tempfile.TemporaryDirectory() as cache:
            for method, mode, metric in ((LABEL, "multiclass", "roc_auc_weighted_ovr"),
                                         (ConformalRiskControl, "multilabel", "label_auroc")):
                result = self.run_one(method, mode, metric, Path(cache))
                self.assertEqual(result.status, "success", result.metadata)
                with np.load(result.artifact) as saved:
                    truth, prob = saved["y_true"], saved["y_prob"]
                if mode == "multiclass":
                    expected = roc_auc_score(truth, prob, average="weighted", multi_class="ovr")
                else:
                    expected = np.mean([roc_auc_score(truth[:, c], prob[:, c]) for c in range(3)])
                self.assertAlmostEqual(result.metrics[metric], expected)


if __name__ == "__main__":
    unittest.main()
