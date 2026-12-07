"""Worst-slab coverage, and CPBench runs that report it."""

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
from pyhealth.metrics.prediction_set import _worst_slab, worst_slab_coverage
from pyhealth.models import MLP


def sets_from(covered):
    return np.stack([covered, ~covered], axis=1), np.zeros(len(covered), int)


class TestMetric(unittest.TestCase):
    def test_finds_an_under_covered_region(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4000, 3))
        covered = np.where(x[:, 0] > 0.7, rng.random(4000) < 0.4, rng.random(4000) < 0.98)
        value = worst_slab_coverage(*sets_from(covered), x, delta=0.2)
        self.assertLess(value, 0.65)
        self.assertGreater(value, 0.25)

    def test_stays_near_the_marginal_when_coverage_is_uniform(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(4000, 3))
        covered = rng.random(4000) < 0.9
        self.assertAlmostEqual(worst_slab_coverage(*sets_from(covered), x), 0.9, delta=0.04)

    def test_the_search_data_is_not_the_measurement_data(self):
        # noise only: searching and measuring on the same points would report far less
        rng = np.random.default_rng(2)
        x = rng.normal(size=(400, 20))
        values = []
        for seed in range(20):
            covered = np.random.default_rng(seed).random(400) < 0.8
            values.append(worst_slab_coverage(*sets_from(covered), x, seed=seed))
        self.assertAlmostEqual(np.nanmean(values), 0.8, delta=0.04)

    def test_slab_search_by_hand(self):
        z = np.arange(10.0)[:, None]
        covered = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 0], float)
        direction, low, high = _worst_slab(z, covered, 0.2, 10)
        self.assertEqual((direction, low, high), (0, 3.0, 4.0))  # two points, none covered
        _, low, high = _worst_slab(z, covered, 0.5, 10)
        # of the slabs with at least five points, 3..9 is the worst: 4 of 7 covered
        self.assertEqual((low, high), (3.0, 9.0))
        # a second direction in reverse order finds the same set
        both = np.concatenate([np.zeros((10, 1)), -z], axis=1)
        direction, low, high = _worst_slab(both, covered, 0.2, 10)
        self.assertEqual((direction, low, high), (1, -4.0, -3.0))

    def test_a_slab_holds_every_point_tied_with_its_ends(self):
        z = np.repeat([0.0, 1.0, 2.0], [3, 3, 4])[:, None]
        covered = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 1], float)
        # two uncovered points share the value 1 with a covered one: the slab is all three
        self.assertEqual(_worst_slab(z, covered, 0.2, 10), (0, 1.0, 1.0))
        # identical features: the only slab is everything
        x = np.zeros((200, 3))
        covered = np.arange(200) % 10 != 0
        self.assertAlmostEqual(worst_slab_coverage(*sets_from(covered), x), 0.9, delta=0.05)

    def test_seeded(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(300, 4))
        args = (*sets_from(rng.random(300) < 0.8), x)
        self.assertEqual(worst_slab_coverage(*args, seed=5), worst_slab_coverage(*args, seed=5))
        self.assertNotEqual(
            [worst_slab_coverage(*args, seed=s) for s in range(4)],
            [worst_slab_coverage(*args, seed=0)] * 4,
        )

    def test_bad_input(self):
        sets, y = sets_from(np.ones(10, bool))
        x = np.zeros((10, 2))
        for kwargs in ({"delta": 0}, {"delta": 1.5}, {"search_fraction": 0}, {"search_fraction": 0.99}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                worst_slab_coverage(sets, y, x, **kwargs)
        with self.assertRaises(ValueError):
            worst_slab_coverage(sets, y, x[:5])
        with self.assertRaises(ValueError):
            worst_slab_coverage(sets, y, np.full((10, 2), np.nan))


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
