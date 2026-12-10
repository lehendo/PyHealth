"""Synthetic shifts: thin the held-out rows by class or by an embedding coordinate."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.redraws import shift_rows
from tests.core.test_cpbench_redraws import BLOCKS, document, make_evaluation


class TestShiftRows(unittest.TestCase):
    def test_label_shift_moves_the_class_proportions_as_stated(self):
        rng = np.random.default_rng(0)
        binary = (rng.random(300_000) < 0.2).astype(int)
        for strength in (-1.0, 0.0, 1.0, 2.0):
            with self.subTest(strength=strength):
                kept = shift_rows(binary, kind="label", strength=strength, seed=1, index=0)
                odds = 0.25 * np.exp(strength)
                self.assertAlmostEqual(binary[kept].mean(), odds / (1 + odds), delta=0.01)
        three = rng.choice(3, size=300_000, p=[0.5, 0.3, 0.2])
        kept = shift_rows(three, kind="label", strength=2.0, seed=1, index=0)
        target = np.array([0.5, 0.3 * np.exp(1.0), 0.2 * np.exp(2.0)])
        np.testing.assert_allclose(np.bincount(three[kept]) / kept.sum(), target / target.sum(), atol=0.01)

    def test_label_shift_leaves_the_features_given_the_class_alone(self):
        rng = np.random.default_rng(1)
        labels = (rng.random(200_000) < 0.5).astype(int)
        features = rng.normal(labels[:, None] * 2.0, 1.0, (200_000, 2))
        kept = shift_rows(labels, features, kind="label", strength=1.5, seed=2, index=0)
        for c in (0, 1):
            np.testing.assert_allclose(
                features[kept & (labels == c)].mean(0), features[labels == c].mean(0), atol=0.03
            )

    def test_covariate_shift_tilts_the_density_along_the_main_direction(self):
        rng = np.random.default_rng(2)
        points = rng.normal(0, 1, (300_000, 3)) * np.array([3.0, 1.0, 0.5])  # main direction: axis 0
        labels = np.zeros(len(points), dtype=int)
        z = (points[:, 0] - points[:, 0].mean()) / points[:, 0].std()
        for strength in (0.5, 1.0, -1.0, 2.0):
            with self.subTest(strength=strength):
                kept = shift_rows(labels, points, kind="covariate", strength=strength, seed=3, index=0)
                tilt = np.exp(strength * z)
                weight = np.minimum(tilt, np.quantile(tilt, 0.95))  # the documented, capped density ratio
                self.assertAlmostEqual(z[kept].mean(), (z * weight).sum() / weight.sum(), delta=0.03)
                np.testing.assert_allclose(points[kept, 1:].mean(0), 0.0, atol=0.03)
        positive = shift_rows(labels, points, kind="covariate", strength=1.0, seed=3, index=0)
        self.assertGreater(points[positive, 0].mean(), 0)  # the sign of the direction is fixed

    def test_a_long_tailed_score_still_keeps_a_workable_share_of_the_rows(self):
        rng = np.random.default_rng(6)
        p = 1 - rng.beta(0.3, 30, 100_000)  # a model that is sure about nearly everyone
        labels = (rng.random(len(p)) < 0.02).astype(int)
        for strength in (-3.0, -1.0, 1.0, 3.0):
            with self.subTest(strength=strength):
                kept = shift_rows(labels, kind="confidence", strength=strength, seed=1, index=0, probabilities=p)
                self.assertGreater(kept.mean(), 0.03)

    def test_confidence_shift_moves_towards_the_inputs_the_model_is_sure_or_unsure_about(self):
        rng = np.random.default_rng(4)
        p = 1 / (1 + np.exp(-rng.normal(0, 1.5, 200_000)))  # positive-class probabilities
        labels = (rng.random(len(p)) < p).astype(int)
        confidence = np.maximum(p, 1 - p)
        up = shift_rows(labels, kind="confidence", strength=1.0, seed=5, index=0, probabilities=p)
        down = shift_rows(labels, kind="confidence", strength=-1.0, seed=5, index=0, probabilities=p)
        self.assertGreater(confidence[up].mean(), confidence.mean() + 0.02)
        self.assertLess(confidence[down].mean(), confidence.mean() - 0.02)
        self.assertLess((labels == (p > 0.5))[down].mean(), (labels == (p > 0.5)).mean())  # it errs more there
        both = np.stack([1 - p, p], axis=1)  # the same shift from (n, classes) probabilities
        np.testing.assert_array_equal(up, shift_rows(labels, kind="confidence", strength=1.0, seed=5, index=0, probabilities=both))
        self.assertTrue(shift_rows(labels, kind="confidence", strength=0.0, seed=5, index=0, probabilities=p).all())

    def test_strength_zero_keeps_everything_and_the_draw_is_reproducible(self):
        labels = np.arange(1000) % 3
        points = np.random.default_rng(3).normal(size=(1000, 4))
        for kind in ("label", "covariate"):
            with self.subTest(kind=kind):
                self.assertTrue(shift_rows(labels, points, kind=kind, strength=0.0, seed=1, index=2).all())
                a = shift_rows(labels, points, kind=kind, strength=1.0, seed=1, index=2)
                np.testing.assert_array_equal(a, shift_rows(labels, points, kind=kind, strength=1.0, seed=1, index=2))
                self.assertFalse(np.array_equal(a, shift_rows(labels, points, kind=kind, strength=1.0, seed=1, index=3)))
                self.assertFalse(np.array_equal(a, shift_rows(labels, points, kind=kind, strength=1.0, seed=2, index=2)))
                self.assertLess(a.sum(), 1000)

    def test_bad_input(self):
        labels, points = np.arange(10) % 2, np.zeros((10, 2))
        for kwargs, args in (
            ({"kind": "other", "strength": 1}, (labels,)),
            ({"kind": "label", "strength": float("nan")}, (labels,)),
            ({"kind": "label", "strength": 1}, (np.zeros((3, 2)),)),
            ({"kind": "label", "strength": 1}, (np.array([]),)),
            ({"kind": "covariate", "strength": 1}, (labels,)),  # no embeddings
            ({"kind": "covariate", "strength": 1}, (labels, points[:5])),
            ({"kind": "covariate", "strength": 1}, (labels, points)),  # no spread
            ({"kind": "confidence", "strength": 1}, (labels,)),  # no probabilities
            ({"kind": "confidence", "strength": 1, "probabilities": np.full(10, 0.7)}, (labels,)),  # no spread
            ({"kind": "confidence", "strength": 1, "probabilities": np.ones(4)}, (labels,)),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                shift_rows(*args, seed=0, index=0, **kwargs)


def shifted(index, shift, **kwargs):
    params = copy.deepcopy(dict(make_evaluation(index, **kwargs).params))
    params["protocol"]["redraw"]["test_shift"] = shift
    return Evaluation(params)


def saved(item, directory, fields=("y_prob",)):
    _, _, model = preparation.prepare_evaluation(
        item,
        required=("calibration", "test"),
        outputs={"calibration": fields, "test": fields},
        cache_dir=Path(directory),
    )
    return model.predictions


class TestThroughTheBenchmark(unittest.TestCase):
    def test_only_the_test_rows_are_thinned_with_source_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            plain = saved(make_evaluation(1), directory)
            moved = saved(shifted(1, {"kind": "label", "strength": 1.0}), directory)
        np.testing.assert_array_equal(moved["calibration"]["y_prob"], plain["calibration"]["y_prob"])
        self.assertLess(len(moved["test"]["y_true"]), len(plain["test"]["y_true"]))
        remaining = list(plain["test"]["batch:patient_id"])
        for patient in moved["test"]["batch:patient_id"]:
            remaining.remove(patient)  # every kept row is a row of the unshifted test part

    def test_target_calibration_thins_the_calibration_rows_like_the_test_rows(self):
        shift = {"kind": "label", "strength": 1.5, "calibration": "target"}
        with tempfile.TemporaryDirectory() as directory:
            plain = saved(make_evaluation(2), directory)
            moved = saved(shifted(2, shift), directory)
        self.assertLess(len(moved["calibration"]["y_true"]), len(plain["calibration"]["y_true"]))
        # the class mix of both parts moved the same way: towards the higher classes
        for part in ("calibration", "test"):
            self.assertGreater(moved[part]["y_true"].mean(), plain[part]["y_true"].mean(), part)

    def test_every_method_sees_the_same_rows(self):
        shift = {"kind": "covariate", "strength": 1.0}
        with tempfile.TemporaryDirectory() as directory:
            few = saved(shifted(0, shift), directory, ("y_prob",))
            many = saved(shifted(0, shift), directory, ("y_prob", "embed"))
        for part in ("calibration", "test"):
            np.testing.assert_array_equal(few[part]["batch:patient_id"], many[part]["batch:patient_id"])
        self.assertIn("embed", many["test"])

    def test_strength_zero_changes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            plain = CPBench().evaluate([make_evaluation(1)], cache_dir=Path(directory))
            zero = CPBench().evaluate([shifted(1, {"kind": "label", "strength": 0.0})], cache_dir=Path(directory))
        self.assertEqual(list(plain.values())[0].metrics, list(zero.values())[0].metrics)

    def test_a_shifted_run_executes_and_is_a_different_evaluation(self):
        item = shifted(1, {"kind": "covariate", "strength": 1.0})
        self.assertNotEqual(item.id, make_evaluation(1).id)
        self.assertNotEqual(item.id, shifted(1, {"kind": "covariate", "strength": 2.0}).id)
        with tempfile.TemporaryDirectory() as directory:
            result = CPBench().evaluate([item], cache_dir=Path(directory))[item]
        self.assertEqual(result.status, "success", result.metadata)

    def test_a_confidence_shift_runs_from_the_saved_probabilities(self):
        item = shifted(1, {"kind": "confidence", "strength": -1.0})
        with tempfile.TemporaryDirectory() as directory:
            plain = saved(make_evaluation(1), directory)
            moved = saved(item, directory)
            result = CPBench().evaluate([item], cache_dir=Path(directory))[item]
        self.assertEqual(result.status, "success", result.metadata)
        self.assertLess(len(moved["test"]["y_true"]), len(plain["test"]["y_true"]))

    def test_it_needs_cached_outputs(self):
        item = shifted(1, {"kind": "label", "strength": 1.0})
        result = CPBench().evaluate([item])[item]
        self.assertEqual(result.status, "failed")
        self.assertIn("cache", str(result.metadata))

    def test_malformed_shifts_are_rejected(self):
        for bad in (
            {"kind": "label"},
            {"strength": 1.0},
            {"kind": "other", "strength": 1.0},
            {"kind": "label", "strength": "1"},
            {"kind": "label", "strength": True},
            {"kind": "label", "strength": 1.0, "calibration": "both"},
            {"kind": "label", "strength": 1.0, "extra": 1},
            [("label", 1.0)],
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "test_shift"):
                CPBench().evaluate([shifted(0, bad)])


class TestSuite(unittest.TestCase):
    def test_a_list_of_shifts_is_one_more_axis_of_the_grid(self):
        shifts = [{"kind": "label", "strength": 1.0}, {"kind": "covariate", "strength": 0.5, "calibration": "target"}]
        spec = parse_suite(document(seeds=[1], redraws={"count": 2, "calibration_patients": [10, 20], "test_shift": shifts}))
        self.assertEqual(spec.redraws.test_shift, (("label", 1.0, "source"), ("covariate", 0.5, "target")))
        runs = expand(spec, dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2 * 2 * 2)  # budgets x shifts x re-draws
        self.assertEqual({r.cell_key for r in runs} and len({r.cell_key for r in runs}), 4)
        for run in runs:
            block = run.evaluation.params["protocol"]["redraw"]["test_shift"]
            self.assertIn(block["kind"], ("label", "covariate"))
        labels = {r.evaluation.params["protocol"]["redraw"]["test_shift"]["calibration"] for r in runs}
        self.assertEqual(labels, {"source", "target"})

    def test_without_shifts_nothing_is_added(self):
        for run in expand(parse_suite(document(seeds=[1])), dataset_blocks=BLOCKS):
            self.assertNotIn("test_shift", run.evaluation.params["protocol"]["redraw"])

    def test_invalid_shifts(self):
        for bad in (
            [{"kind": "label"}], [{"strength": 1}], [{"kind": "x", "strength": 1}],
            [{"kind": "label", "strength": True}], [{"kind": "label", "strength": 1, "calibration": "z"}],
            [{"kind": "label", "strength": 1}, {"kind": "label", "strength": 1}], ["label"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_suite(document(redraws={"count": 2, "test_shift": bad}))


if __name__ == "__main__":
    unittest.main()
