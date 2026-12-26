"""CPBench runs that report worst-slab coverage."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.predictionset import LABEL, AdaptiveConformalInference
from pyhealth.datasets import PatientSplit
from pyhealth.metrics.prediction_set import worst_slab_coverage
from pyhealth.models import MLP


def evaluation(method=LABEL, *, metrics=("set_size", "worst_slab_coverage"), mode="multiclass",
               options=None, redraw=None, feedback="none"):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": [0.4, 0.3, 0.3], "seed": 3}},
        "seed": 3, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": feedback,
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
    return Evaluation({
        "dataset": {"class": SyntheticDataset, "params": {"seed": 5, "mode": mode, "groups": 3,
                                                         "n_test": 90, "n_calibration": 90}},
        "task": {"class": SyntheticTask, "params": {"mode": mode}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 2}},
        "method": {"class": method, "params": {"alpha": 0.2},
                   "options": {"calibration_kwargs": {}} if options is None else options},
        "metrics": list(metrics),
        "protocol": protocol,
    })

def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestHarness(unittest.TestCase):
    def check(self, item, directory):
        result = run(item, Path(directory))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sorted(result.metrics), ["set_size", "worst_slab_coverage"])
        with np.load(result.artifact) as saved:
            sets, labels = saved["y_predset"], saved["y_true"]
            rows = saved["stream_position_row"] if "stream_position_row" in saved.files else None
        _, _, model = preparation.prepare_evaluation(
            item, required=("test",), outputs={"test": ("embed",)}, cache_dir=Path(directory)
        )
        embeddings = model.predictions["test"]["embed"]
        if rows is not None:
            embeddings = embeddings[rows]
        expected = worst_slab_coverage(sets, labels, embeddings, seed=3)
        np.testing.assert_equal(result.metrics["worst_slab_coverage"], expected)
        return result

    def test_binary_redrawn_and_ordered_runs(self):
        cases = {
            "multiclass": evaluation(),
            "binary": evaluation(mode="binary"),
            "redraw": evaluation(redraw=1),
            "ordered stream": evaluation(
                AdaptiveConformalInference, feedback="immediate",
                options={"calibration_kwargs": {}, "order_by": "group"},
            ),
        }
        for name, item in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                self.check(item, directory)

    def test_other_results_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            with_slab = run(evaluation(), Path(directory))
            without = run(evaluation(metrics=("set_size",)), Path(directory))
        self.assertEqual(with_slab.metrics["set_size"], without.metrics["set_size"])

    def test_embeddings_for_other_samples_are_refused(self):
        original = preparation.prepare_evaluation

        def shuffled(item, **kwargs):
            params, splits, model = original(item, **kwargs)
            model.predictions["test"]["y_true"] = model.predictions["test"]["y_true"][::-1].copy()
            return params, splits, model

        with tempfile.TemporaryDirectory() as directory, patch(
            "pyhealth.benchmarks.cpbench.shared.worst_slab.prepare_evaluation", shuffled
        ):
            result = run(evaluation(), Path(directory))
        self.assertEqual(result.status, "failed")
        self.assertIn("different samples", str(result.metadata))

    def test_misuse_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            for item, cache, message in (
                (evaluation(), None, "needs a cache_dir"),
                (evaluation(metrics=("worst_slab_coverage",)), Path(directory), "together with another"),
            ):
                result = run(item, cache)
                self.assertEqual(result.status, "failed")
                self.assertIn(message, str(result.metadata))


if __name__ == "__main__":
    unittest.main()
