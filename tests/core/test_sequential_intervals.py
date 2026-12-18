"""NexCP (Barber et al. 2023, Eq. 11) and SPCI (Xu and Xie 2023, Algorithm 1)."""

import math
import unittest

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.calib.predictionset import AdaptiveConformalInference, NexCP, SPCI
from pyhealth.calib.predictionset.sequential_intervals import weighted_quantile
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _regression_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True))


def _prepared(cls, residuals, **kwargs):
    method = cls(_regression_model(), alpha=kwargs.pop("alpha", 0.1), **kwargs)
    method._signed = np.asarray(residuals, dtype=float)
    method._calibration_scores = np.abs(method._signed)
    method._check_calibration(len(residuals))
    method.reset()
    return method


class TestWeightedQuantile(unittest.TestCase):
    def test_hand_checked_values_with_mass_at_infinity(self):
        values, weights = np.array([2.0, 1.0, 3.0]), np.array([0.5, 0.25, 1.0])         # weights of residuals 1, 2, 3 after sorting by value: 0.25, 0.5, 1
        # total 1.75 + 1 at infinity = 2.75: cumulative 0.0909, 0.2727, 0.6364
        self.assertEqual(weighted_quantile(values, weights, 0.2, infinite_weight=1.0), 2.0)
        self.assertEqual(weighted_quantile(values, weights, 0.5, infinite_weight=1.0), 3.0)
        self.assertTrue(math.isinf(weighted_quantile(values, weights, 0.95, infinite_weight=1.0)))


class TestNexCP(unittest.TestCase):
    def test_threshold_matches_a_hand_calculation(self):
        # history 1, 2, 3 (3 is the newest) and rho 0.5: the weights rho ** (n + 1 - i) are 0.125, 0.25, 0.5 (sum 0.875), the normaliser is
        # 1 + 0.875 = 1.875, so the cumulative mass at the values 1, 2, 3 is 0.0667, 0.2, 0.4667 and 0.5333 sits at infinity
        for alpha, expected in ((0.97, 1.0), (0.9, 2.0), (0.8, 2.0), (0.7, 3.0), (0.5, math.inf), (0.05, math.inf)):
            method = _prepared(NexCP, [1.0, 2.0, 3.0], alpha=alpha, rho=0.5, tolerance=0.0)
            low, high = method._offsets()
            self.assertEqual(high, expected, alpha); self.assertEqual(low, -expected, alpha)

    def test_rho_one_is_split_conformal(self):
        rng = np.random.default_rng(0)
        residuals = rng.normal(size=199)
        for alpha in (0.05, 0.1, 0.3):
            _, high = _prepared(NexCP, residuals, alpha=alpha, rho=1.0)._offsets()
            rank = int(math.ceil((1 - alpha) * (len(residuals) + 1)))
            self.assertEqual(high, np.sort(np.abs(residuals))[rank - 1])

    def test_dropping_negligible_weights_does_not_change_the_interval(self):
        rng = np.random.default_rng(1)
        residuals = rng.normal(size=6000) * np.linspace(1, 3, 6000)
        a, b = _prepared(NexCP, residuals, rho=0.99), _prepared(NexCP, residuals, rho=0.99, tolerance=0.0)
        self.assertEqual(a._keep, int(math.ceil(math.log(1e-12) / math.log(0.99))))
        self.assertAlmostEqual(a._offsets()[1], b._offsets()[1], places=9)

    def test_it_tracks_a_drifting_error_scale_better_than_split_conformal(self):
        rng = np.random.default_rng(2)
        scale = np.linspace(1.0, 4.0, 4000)
        errors = rng.normal(size=4000) * scale
        covered = {}
        for rho in (0.99, 1.0):
            method = _prepared(NexCP, errors[:500], rho=rho)
            hits = []
            for e in errors[500:]:
                low, high = method._offsets()
                hits.append(low <= e <= high)
                method._observe(e)
            covered[rho] = np.mean(hits[1000:])
        self.assertGreater(covered[0.99], covered[1.0] + 0.03)
        self.assertLess(abs(covered[0.99] - 0.9), 0.04)

    def test_forward_gives_intervals_and_feedback_moves_the_history(self):
        method = NexCP(_regression_model(), alpha=0.1)
        method._signed = np.random.default_rng(0).normal(size=300); method._calibration_scores = np.abs(method._signed); method.reset()
        out = method(x=torch.zeros(4, 1), y=torch.full((4, 1), 30.0))
        self.assertEqual(tuple(out["y_interval"].shape), (4, 2))
        self.assertEqual(len(method._history), 304)
        method.reset(); self.assertEqual(len(method._history), 300)

    def test_registration_and_argument_checks(self):
        for cls in (NexCP, SPCI):
            self.assertIs(ADAPTERS[cls], ADAPTERS[AdaptiveConformalInference])
        samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(10)]
        binary = MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True))
        for cls in (NexCP, SPCI):
            with self.assertRaises(NotImplementedError):
                cls(binary, alpha=0.1)
        for bad in ({"rho": 0.0}, {"rho": 1.5}, {"tolerance": 1.0}):
            with self.assertRaises(ValueError):
                NexCP(_regression_model(), alpha=0.1, **bad)


class TestSPCI(unittest.TestCase):
    @staticmethod
    def _volatility_clusters(n, seed):
        rng = np.random.default_rng(seed)
        scale = np.repeat(rng.choice([0.5, 3.0], size=n // 40 + 1), 40)[:n]          # calm and wild regimes of 40 steps
        return rng.normal(size=n) * scale

    def test_coverage_on_independent_residuals_is_close_to_nominal(self):
        errors = np.random.default_rng(0).normal(size=1500)
        method = _prepared(SPCI, errors[:400], lags=10, n_trees=30, stride=10)
        hits = []
        for e in errors[400:]:
            low, high = method._offsets(); hits.append(low <= e <= high); method._observe(e)
        self.assertGreater(np.mean(hits), 0.85); self.assertLess(np.mean(hits), 0.95)       # measured 0.886 at the default leaf size

    @staticmethod
    def _ar1(n, rho, seed):
        rng = np.random.default_rng(seed); e = np.zeros(n); z = rng.normal(size=n)
        for t in range(1, n):
            e[t] = rho * e[t - 1] + z[t]
        return e

    def test_autocorrelated_residuals_give_narrower_intervals_with_good_coverage(self):
        errors = self._ar1(1700, 0.8, 0)
        method = _prepared(SPCI, errors[:400], lags=5, n_trees=30, min_samples_leaf=20)
        hits, widths = [], []
        for e in errors[400:]:
            low, high = method._offsets(); hits.append(low <= e <= high); widths.append(high - low); method._observe(e)
        static = 2 * np.quantile(np.abs(errors[:400]), 0.9)
        self.assertGreater(np.mean(hits), 0.82)
        self.assertLess(np.mean(widths), 0.85 * static)

    def test_a_larger_stride_refits_less_often_but_features_follow_every_row(self):
        errors = self._ar1(450, 0.9, 3)
        method = _prepared(SPCI, errors[:300], lags=5, n_trees=10, stride=4)
        offsets = []
        for e in errors[300:312]:
            offsets.append(method._offsets()); method._observe(e)
        self.assertEqual(method._refits, 3)                                # rows 1, 5, 9
        self.assertGreater(len(set(offsets[:4])), 1)                       # the newest residuals change the interval inside a block

    def test_the_shortest_pair_is_chosen_for_a_skewed_distribution(self):
        # residuals mostly tiny with a long right tail: the shortest 90 percent pair is not the 5 / 95 percent pair
        rng = np.random.default_rng(3)
        errors = rng.exponential(size=600)
        method = _prepared(SPCI, errors, lags=3, n_trees=20, min_samples_leaf=20, stride=100, alpha=0.1)
        low, high = method._offsets()
        symmetric = np.quantile(errors, 0.95) - np.quantile(errors, 0.05)
        self.assertLess(high - low, symmetric)
        self.assertLessEqual(low, np.quantile(errors, 0.2))                 # the lower end is near the bottom of the distribution

    def test_argument_checks(self):
        with self.assertRaises(ValueError):
            SPCI(_regression_model(), alpha=0.1, lags=0)
        with self.assertRaises(ValueError):
            SPCI(_regression_model(), alpha=0.1, lags=10, history=12)
        method = SPCI(_regression_model(), alpha=0.1, lags=10)
        method._signed = np.zeros(20)
        with self.assertRaises(ValueError):
            method._check_calibration(20)


if __name__ == "__main__":
    unittest.main()
