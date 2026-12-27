"""Deep ensembles through CPBench."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.model_outputs import load_model_predictions
from pyhealth.calib.predictionset import BaseConformal, DeepEnsemble
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP


def evaluation(mode="multiclass", method=DeepEnsemble, redraw=None, size=3):
    protocol = {
        "split": {"class": PatientSplit,
                  "params": {"ratios": [0.4, 0.6] if redraw is not None else [0.4, 0.4, 0.2], "seed": 7}},
        "seed": 7, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": "none",
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
    options = {"calibration_kwargs": {}}
    if method is DeepEnsemble:
        options["ensemble"] = {"size": size}
    return Evaluation({
        "dataset": {"class": SyntheticDataset,
                    "params": {"seed": 5, "mode": mode, "n_train": 60, "n_calibration": 60, "n_test": 30}},
        "task": {"class": SyntheticTask, "params": {"mode": mode}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 2}},
        "method": {"class": method, "params": {"alpha": 0.2}, "options": options},
        "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
        "protocol": protocol,
    })


def run(item, cache_dir=None):
    result = CPBench().evaluate([item], cache_dir=cache_dir)[item]
    assert result.status == "success", result.metadata
    return result


def cached_probabilities(root, role="test"):
    """The saved outputs of every cached model for one split."""
    found = []
    for path in sorted((root / "cpbench" / "predictions" / "base").glob(f"*/{role}.npz")):
        found.append(load_model_predictions(path)[0][role]["y_prob"])
    return found


class TestDeepEnsembleAdapter(unittest.TestCase):
    def test_averages_distinct_members_and_reuses_the_first(self):
        for mode in ("multiclass", "binary"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run(evaluation(mode, BaseConformal), root)
                checkpoints = root / "cpbench" / "checkpoints"
                (first,) = [p for p in checkpoints.iterdir() if p.is_dir()]
                weights = (first / "model.ckpt").read_bytes()

                result = run(evaluation(mode), root)
                self.assertEqual(result.metadata["members"], 3)
                self.assertEqual(len([p for p in checkpoints.iterdir() if p.is_dir()]), 3)
                self.assertEqual((first / "model.ckpt").read_bytes(), weights)

                members = cached_probabilities(root)
                self.assertEqual(len(members), 3)
                for i in range(3):
                    for j in range(i):
                        self.assertFalse(np.allclose(members[i], members[j]))
                mean = np.mean(members, axis=0)
                if mode == "binary":
                    mean = np.concatenate([1 - mean, mean], axis=1)
                with np.load(result.artifact) as saved:
                    np.testing.assert_allclose(saved["y_prob"], mean, rtol=1e-5)

                with patch.object(preparation, "train_model", side_effect=AssertionError("retrained")):
                    again = run(evaluation(mode), root)
                self.assertEqual(again.metrics, result.metrics)

    def test_redraws_share_the_members(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = run(evaluation(redraw=0), root)
            with patch.object(preparation, "train_model", side_effect=AssertionError("retrained")):
                second = run(evaluation(redraw=1), root)
            with np.load(first.artifact) as a, np.load(second.artifact) as b:
                self.assertFalse(a["y_prob"].shape == b["y_prob"].shape and np.allclose(a["y_prob"], b["y_prob"]))

    def test_without_a_cache(self):
        result = run(evaluation(size=2))
        self.assertEqual(result.metadata["members"], 2)

    def test_bad_size(self):
        item = evaluation(size=1)
        result = CPBench().evaluate([item])[item]
        self.assertEqual(result.status, "failed")
        self.assertIn("ensemble size", str(result.metadata))


if __name__ == "__main__":
    unittest.main()
