"""AgACI (Zaffran et al. 2022, Algorithm 1) and the BOA aggregation it uses (Wintenberger 2017, Figure 2)."""

import math
import unittest

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.calib.predictionset import AdaptiveConformalInference, AgACI
from pyhealth.calib.predictionset.online_adaptive import BernsteinOnlineAggregation
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _regression_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True))


class TestBOA(unittest.TestCase):
    def test_two_rounds_match_figure_two_by_hand(self):
        boa = BernsteinOnlineAggregation(2)
        np.testing.assert_allclose(boa.weights(), [0.5, 0.5])
        ell = np.array([0.5, -0.25])
        boa.update(ell)
        # round 1: eta_0 = 0; E = 2^(k+1) with k the smallest integer such that max|ell| <= 2^k: k = -1 for 0.5 (2^-1) and k = -2 for 0.25
        e = np.array([2.0 ** 0, 2.0 ** -1])
        cumulative = 0.5 * (ell * (1 + 0 * ell) + e * 0)
        eta = np.minimum(1 / e, np.sqrt(math.log(2) / ell ** 2))
        np.testing.assert_allclose(boa.cumulative, cumulative)
        np.testing.assert_allclose(boa.eta, eta)
        raw = eta * np.exp(-eta * cumulative)
        np.testing.assert_allclose(boa.weights(), raw / raw.sum())
        ell2 = np.array([0.1, 0.4])
        boa.update(ell2)
        max_abs = np.maximum(np.abs(ell), np.abs(ell2))
        e2 = 2.0 ** (np.ceil(np.log2(max_abs)) + 1)
        cumulative2 = cumulative + 0.5 * (ell2 * (1 + eta * ell2) + e2 * (eta * ell2 > 0.5))
        eta2 = np.minimum(1 / e2, np.sqrt(math.log(2) / (ell ** 2 + ell2 ** 2)))
        np.testing.assert_allclose(boa.cumulative, cumulative2)
        np.testing.assert_allclose(boa.eta, eta2)

    def test_weights_concentrate_on_the_better_expert_and_shapes_broadcast(self):
        boa = BernsteinOnlineAggregation(3, shape=(2, 4))
        rng = np.random.default_rng(0)
        for _ in range(200):
            ell = rng.normal(size=(3, 2, 4)) * 0.2
            ell[0] -= 0.3                                       # expert 0 always has the smaller loss
            boa.update(ell)
        weights = boa.weights()
        self.assertEqual(weights.shape, (3, 2, 4))
        np.testing.assert_allclose(weights.sum(axis=0), 1.0)
        self.assertTrue((weights[0] > 0.9).all())

    def test_a_single_expert_always_has_weight_one(self):
        boa = BernsteinOnlineAggregation(1)
        boa.update(np.array([1.0]))
        np.testing.assert_allclose(boa.weights(), [1.0])


class TestAgACI(unittest.TestCase):
    def _method(self, **kwargs):
        method = AgACI(_regression_model(), alpha=0.1, **kwargs)
        method._calibration_scores = np.abs(np.random.default_rng(0).normal(size=200))
        method.reset()
        return method

    def test_first_interval_is_the_mean_of_the_experts_and_symmetric_at_the_start(self):
        method = self._method()
        radii, lower, upper = method._bounds(5.0)
        agg_lower, agg_upper = method._aggregate(lower, upper)
        self.assertAlmostEqual(agg_lower, lower.mean()); self.assertAlmostEqual(agg_upper, upper.mean())
        self.assertAlmostEqual(5.0 - agg_lower, agg_upper - 5.0)
        self.assertTrue(np.isfinite(lower).all() and np.isfinite(upper).all())

    def test_experts_are_clipped_to_the_threshold(self):
        method = self._method(threshold=0.5)
        method.expert_alpha[:] = 0.0                      # level 0: infinite radius
        radii, lower, upper = method._bounds(0.0)
        self.assertTrue(np.isinf(radii).all()); np.testing.assert_allclose(upper, 0.5); np.testing.assert_allclose(lower, -0.5)

    def test_one_feedback_step_updates_experts_and_aggregators_by_the_paper_rules(self):
        method = self._method(gammas=(0.0, 0.05))
        point, truth = 0.0, 3.0                          # far outside every interval
        radii, lower, upper = method._bounds(point)
        agg_lower, agg_upper = method._aggregate(lower, upper)
        method._feedback(point, truth, radii, lower, upper, agg_lower, agg_upper)
        np.testing.assert_allclose(method.expert_alpha, [0.1 + 0.0 * (0.1 - 1), 0.1 + 0.05 * (0.1 - 1)])
        ell_low = (float(truth < agg_lower) - 0.05) * (lower - agg_lower)
        ell_up = (float(truth < agg_upper) - 0.95) * (upper - agg_upper)
        np.testing.assert_allclose(method._boa_lower.cumulative, 0.5 * ell_low)
        np.testing.assert_allclose(method._boa_upper.cumulative, 0.5 * ell_up)
        self.assertEqual(len(method._sorted), 201)

    def test_long_run_coverage_under_a_variance_shift(self):
        rng = np.random.default_rng(1)
        method = self._method(threshold=30.0)            # the clip must lie above the quantile after the shift
        covered = []
        for t in range(4000):
            scale = 1.0 if t < 2000 else 2.5
            truth = float(rng.normal(scale=scale))
            radii, lower, upper = method._bounds(0.0)
            agg_lower, agg_upper = method._aggregate(lower, upper)
            covered.append(agg_lower <= truth <= agg_upper)
            method._feedback(0.0, truth, radii, lower, upper, agg_lower, agg_upper)
        self.assertLess(abs(np.mean(covered) - 0.9), 0.04)

    def test_forward_returns_an_interval_and_feedback_changes_the_next_one(self):
        method = self._method()
        model = method.model
        batch = {"x": torch.zeros(3, 1)}
        first = method(**batch)["y_interval"]
        self.assertEqual(tuple(first.shape), (3, 2)); self.assertTrue(bool((first[:, 0] <= first[:, 1]).all()))
        method.reset()
        with_labels = method(**batch, y=torch.full((3, 1), 50.0))["y_interval"]
        after = method(**batch)["y_interval"]
        self.assertTrue(bool((after[0, 1] - after[0, 0]) >= (with_labels[0, 1] - with_labels[0, 0]) - 1e-9))     # misses widen the intervals

    def test_regression_only_registration_and_argument_checks(self):
        self.assertIs(ADAPTERS[AgACI], ADAPTERS[AdaptiveConformalInference])
        samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(10)]
        binary = MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True))
        with self.assertRaises(NotImplementedError):
            AgACI(binary, alpha=0.1)
        for bad in ({"gammas": ()}, {"gammas": (-0.1, 0.1)}, {"threshold": 0.0}):
            with self.assertRaises(ValueError):
                AgACI(_regression_model(), alpha=0.1, **bad)


class TestAgACIClip(unittest.TestCase):
    def test_the_default_clip_is_twice_the_largest_calibration_residual(self):
        method = AgACI(_regression_model(), alpha=0.1)
        method._calibration_scores = np.array([0.5, 1.0, 3.0])
        method.reset()
        self.assertEqual(method._clip, 6.0)


if __name__ == "__main__":
    unittest.main()
