"""RLCP, conditional calibration, DtACI and conformal PID."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.calib.predictionset import (
    RLCP, AdaptiveConformalInference, BaseConformal, ConditionalCalibration, ConformalPID, DynamicallyTunedACI, NeighborhoodLabel,
)
from pyhealth.calib.predictionset import conditional_calibration as module
from pyhealth.calib.predictionset.conditional_calibration import dual_variable, features
from pyhealth.calib.predictionset.rlcp import rlcp_threshold, rlcp_thresholds
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _binary_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(20)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}))


def _multiclass_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 3} for i in range(30)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}))


class TestRLCP(unittest.TestCase):
    def test_equal_weights_give_the_split_conformal_threshold(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        got = rlcp_threshold(scores, np.zeros((4, 2)), np.zeros(2), 0.5, 1e6, np.random.default_rng(0))       # a huge bandwidth: no localization
        self.assertEqual(got, 0.3)                                                    # the ceil(0.5 * 5) = 3rd smallest

    def test_a_far_test_point_has_all_its_weight_on_itself_and_the_set_is_everything(self):
        got = rlcp_threshold(np.array([0.1, 0.2, 0.3]), np.full((3, 2), 100.0), np.zeros(2), 0.1, 0.1, np.random.default_rng(0))
        self.assertEqual(got, np.inf)

    def test_marginal_coverage_and_better_local_coverage_than_split_conformal(self):
        rng = np.random.default_rng(1)
        n, alpha, reps = 300, 0.1, 500
        covered, covered_split, tail, tail_split, tail_count = 0, 0, 0, 0, 0
        for _ in range(reps):
            x = rng.normal(size=n)
            scores = (1 + np.abs(x)) * np.abs(rng.normal(size=n))           # the score scale grows with |x|
            x_test = rng.normal()
            s_test = (1 + abs(x_test)) * abs(rng.normal())
            q = rlcp_threshold(scores, x[:, None], np.array([x_test]), alpha, 0.3, rng)
            q_split = np.sort(scores)[int(np.ceil((n + 1) * (1 - alpha))) - 1]
            covered += s_test <= q
            covered_split += s_test <= q_split
            if abs(x_test) > 1.5:
                tail_count += 1; tail += s_test <= q; tail_split += s_test <= q_split
        self.assertGreater(covered / reps, 1 - alpha - 0.04)                           # Theorem 1
        self.assertGreater(tail / tail_count, tail_split / tail_count)                 # localization helps where the scores are larger

    def test_class_arguments_and_registration(self):
        self.assertIs(ADAPTERS[RLCP], ADAPTERS[BaseConformal])
        with self.assertRaises(ValueError):
            RLCP(_multiclass_model(), alpha=0.1, bandwidth_scale=0.0)
        with self.assertRaises(ValueError):
            RLCP(_multiclass_model(), alpha=1.5)
        from pyhealth.benchmarks.cpbench.adapters.fixed_calibration import required_model_outputs
        import types

        fields = required_model_outputs(types.SimpleNamespace(params={"method": {"class": RLCP}}))
        self.assertEqual(fields["test"], ("y_prob", "embed")); self.assertEqual(fields["calibration"], ("y_prob", "embed"))


class TestConditionalCalibration(unittest.TestCase):
    def test_features_shapes(self):
        probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
        self.assertEqual(features(probs).shape, (2, 3)); self.assertEqual(features(probs, "probs").shape, (2, 3))
        with self.assertRaises(ValueError):
            features(probs, "other")

    def test_intercept_only_dual_reproduces_split_conformal(self):
        rng = np.random.default_rng(0)
        n, alpha = 40, 0.2
        scores = np.sort(rng.uniform(size=n)); phi = np.ones((n, 1))
        k = int(np.ceil((n + 1) * (1 - alpha)))
        quantile = scores[k - 1]
        for candidate in (quantile - 1e-3, quantile + 1e-3, scores[0] - 0.01, 2.0):
            in_set = dual_variable(scores, phi, np.ones(1), float(candidate), alpha) < 1 - alpha - 1e-9
            self.assertEqual(in_set, candidate <= quantile)

    def test_group_indicators_reproduce_group_wise_split_conformal(self):
        rng = np.random.default_rng(1)
        alpha = 0.25
        group = np.array([0] * 30 + [1] * 20)
        scores = rng.uniform(size=50) + 0.5 * group                 # the second group has larger scores
        phi = np.eye(2)[group]
        for g in (0, 1):
            mine = np.sort(scores[group == g]); m = len(mine)
            quantile = mine[int(np.ceil((m + 1) * (1 - alpha))) - 1]
            for candidate in (quantile - 1e-3, quantile + 1e-3):
                eta = dual_variable(scores, phi, np.eye(2)[g], float(candidate), alpha)
                self.assertEqual(eta < 1 - alpha - 1e-9, candidate <= quantile)

    def test_set_rows_are_nested_in_the_score_and_the_cutoff(self):
        model = _multiclass_model()
        method = ConditionalCalibration(model, alpha=0.2, random_state=0)
        rng = np.random.default_rng(2)
        method.cal_scores_ = rng.uniform(size=60)
        method.cal_phi_ = features(rng.dirichlet(np.ones(3), size=60))
        class_scores = np.array([0.1, 0.5, 0.9]); phi = features(np.array([[0.6, 0.3, 0.1]]))[0]
        loose = method._set_row(class_scores, phi, 0.5)
        tight = method._set_row(class_scores, phi, -0.1)
        self.assertTrue(np.all(loose >= tight))
        self.assertTrue(np.all(np.diff(loose.astype(int)[np.argsort(class_scores)]) <= 0))      # monotone in the score

    def test_registration_and_argument_checks(self):
        self.assertIs(ADAPTERS[ConditionalCalibration], ADAPTERS[BaseConformal])
        with self.assertRaises(ValueError):
            ConditionalCalibration(_multiclass_model(), alpha=0.1, features="nope")
        method = ConditionalCalibration(_multiclass_model(), alpha=0.1)
        with self.assertRaises(RuntimeError):
            method._predict(x=np.zeros((1, 1)))

    def test_a_numerical_solver_failure_is_retried_with_other_settings(self):
        rng = np.random.default_rng(0)
        scores, phi = rng.uniform(size=60), np.column_stack([np.ones(60), rng.uniform(size=60)])
        expected = dual_variable(scores, phi, phi[0], 0.5, 0.1)
        real, calls = module.linprog, []

        def fails_first(*args, **kwargs):
            calls.append(kwargs["method"])
            result = real(*args, **kwargs)
            if len(calls) == 1:
                result.status, result.message = 4, "numerical difficulties"
            return result

        with mock.patch.object(module, "linprog", fails_first):
            self.assertAlmostEqual(dual_variable(scores, phi, phi[0], 0.5, 0.1), expected, places=8)
        self.assertEqual(len(calls), 2)
        with mock.patch.object(module, "linprog", lambda *a, **k: SimpleNamespace(status=4, message="stuck")):
            with self.assertRaisesRegex(RuntimeError, "stuck"):
                dual_variable(scores, phi, phi[0], 0.5, 0.1)


class TestDtACI(unittest.TestCase):
    def _method(self, **kwargs):
        method = DynamicallyTunedACI(_binary_model(), alpha=0.2, **kwargs)
        method._calibration_scores = np.linspace(0.01, 0.99, 50)
        method.reset()
        return method

    def test_defaults_are_the_papers(self):
        method = self._method()
        self.assertEqual(method.gammas, (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128))
        self.assertAlmostEqual(method.sigma, 1 / 1000)
        k, alpha = 8, 0.2
        self.assertAlmostEqual(method.eta, math.sqrt(3 / 500) * math.sqrt((math.log(k * 500) + 2) / ((1 - alpha) ** 2 * alpha ** 2)))
        np.testing.assert_allclose(method.expert_alpha, alpha)
        self.assertAlmostEqual(method.alpha_t, alpha)

    def test_one_update_matches_algorithm_two_by_hand(self):
        method = self._method(gammas=(0.1, 0.3), sigma=0.1, eta=2.0)
        scores = np.sort(np.array(method._calibration_scores))
        score = 0.95                                        # a score above the 80% conformal threshold: both experts err
        m = len(scores)
        beta = 1 - np.sum(scores < score) / (m + 1)
        loss = 0.2 * (beta - 0.2) - min(0.0, beta - 0.2)
        bar = np.exp(-2.0 * loss) * np.ones(2)
        weights = 0.9 * bar + bar.sum() * 0.1 / 2
        threshold = scores[int(np.ceil(0.8 * (m + 1) - 1e-9)) - 1]
        errors = float(score > threshold)
        experts = 0.2 + np.array([0.1, 0.3]) * (0.2 - errors)
        method._update(score, errors)
        np.testing.assert_allclose(method.weights, weights / weights.sum())       # kept normalised: only the ratios enter the update, and a raw product underflows on long streams
        np.testing.assert_allclose(method.expert_alpha, experts)
        self.assertAlmostEqual(method.alpha_t, float(weights / weights.sum() @ experts))
        self.assertEqual(len(method._sorted), m + 1)

    def test_long_run_coverage_under_a_distribution_shift(self):
        rng = np.random.default_rng(3)
        method = self._method()
        errors = []
        for t in range(6000):
            scale = 1.0 if t < 3000 else 3.0                    # the score distribution triples half way
            score = float(rng.exponential(scale))
            threshold = method._threshold()
            errors.append(float(score > threshold))
            method._update(score, errors[-1])
        self.assertLess(abs(np.mean(errors) - 0.2), 0.03)
        self.assertLess(abs(np.mean(errors[3000:3500]) - 0.2), 0.1)          # recovers soon after the shift

    def test_registration_randomized_variant_and_checks(self):
        self.assertIs(ADAPTERS[DynamicallyTunedACI], ADAPTERS[AdaptiveConformalInference])
        method = self._method(randomized=True, seed=1)
        self.assertIn(method.alpha_t, set(method.expert_alpha.tolist()))
        for bad in ({"gammas": ()}, {"gammas": (0.0, 0.1)}, {"interval": 0}, {"sigma": 0.9}):
            with self.assertRaises(ValueError):
                DynamicallyTunedACI(_binary_model(), alpha=0.2, **bad)


class TestConformalPID(unittest.TestCase):
    def _method(self, **kwargs):
        method = ConformalPID(_binary_model(), alpha=0.1, **kwargs)
        method._calibration_scores = np.linspace(0.0, 1.0, 101)
        method.reset()
        return method

    def test_starts_at_the_calibration_quantile_and_tracks_by_equation_seven(self):
        method = self._method(integrator=None)
        q0 = method.q
        self.assertAlmostEqual(q0, np.sort(np.linspace(0.0, 1.0, 101))[int(np.ceil(0.9 * 102 - 1e-9)) - 1])
        eta = 0.1 * 1.0                                      # 0.1 times the largest recent score
        method._update(0.99, 1.0)                           # an error raises the quantile by eta (1 - alpha)
        self.assertAlmostEqual(method.q, q0 + eta * (1 - 0.1))
        method._update(0.1, 0.0)                            # a cover lowers it by eta alpha
        self.assertAlmostEqual(method.q, q0 + eta * 0.9 - eta * 0.1, places=6)

    def test_the_tangent_integrator_matches_the_formula_and_saturates(self):
        method = self._method(integrator="tan")
        method._t, method._error_sum = 100, 2.0
        x = 2.0 * math.log(100) / (100 * method.c_sat)
        self.assertAlmostEqual(method._integrator(), method.score_bound * math.tan(x))
        method._error_sum = 1e6                              # far outside (-pi/2, pi/2): the integrator saturates
        self.assertEqual(method._integrator(), np.inf)
        method._error_sum = -1e6
        self.assertEqual(method._integrator(), -np.inf)
        self.assertEqual(self._method(integrator=None)._integrator(), 0.0)

    def test_long_run_coverage_for_both_variants(self):
        for integrator in (None, "tan"):
            rng = np.random.default_rng(4)
            method = self._method(integrator=integrator, horizon=5000)
            errors = []
            for t in range(5000):
                scale = 0.3 if t < 2500 else 0.6
                score = float(min(1.0, rng.exponential(scale)))
                errors.append(float(score > method._threshold()))
                method._update(score, errors[-1])
            self.assertLess(abs(np.mean(errors) - 0.1), 0.02, integrator)

    def test_registration_and_argument_checks(self):
        self.assertIs(ADAPTERS[ConformalPID], ADAPTERS[AdaptiveConformalInference])
        for bad in ({"integrator": "pid"}, {"eta_scale": 0.0}, {"horizon": 1}, {"delta": 0.0}):
            with self.assertRaises(ValueError):
                ConformalPID(_binary_model(), alpha=0.1, **bad)



class TestEmbeddingOnlyModels(unittest.TestCase):
    def test_outputs_come_from_two_passes_when_a_model_returns_only_the_embedding(self):
        import torch

        from pyhealth.benchmarks.cpbench.shared.model_outputs import collect_model_predictions

        samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(8)]
        dataset = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True)

        class EmbedOnly(MLP):
            def forward(self, embed=False, **kwargs):
                out = super().forward(**kwargs)
                return {"embed": torch.ones(len(out["y_prob"]), 3)} if embed else out

        model = EmbedOnly(dataset).eval()
        got = collect_model_predictions(model, {"calibration": dataset}, {"calibration": ("y_prob", "embed")}, 4)
        self.assertEqual(got["calibration"]["embed"].shape, (8, 3))
        self.assertEqual(len(got["calibration"]["y_prob"]), 8)


class TestRLCPVectorised(unittest.TestCase):
    def test_batch_thresholds_match_the_weighted_quantile_loop_with_the_same_prototypes(self):
        from pyhealth.calib.predictionset.base_conformal import _query_weighted_quantile

        rng = np.random.default_rng(5)
        n, d, batch, alpha, h = 80, 4, 12, 0.2, 1.3
        scores = rng.uniform(size=n); embeddings = rng.normal(size=(n, d)); tests = rng.normal(size=(batch, d)); noise = rng.normal(size=(batch, d))
        got = rlcp_thresholds(scores, embeddings, tests, alpha, h, noise)
        for i in range(batch):
            prototype = tests[i] + h * noise[i]
            all_points = np.vstack([embeddings, tests[i][None]])
            w = np.exp(-np.sum((all_points - prototype) ** 2, axis=1) / (2 * h * h))
            want = _query_weighted_quantile(scores, 1 - alpha, w[:-1], candidate_weight=float(w[-1]), return_inf_on_exhaustion=True)
            self.assertEqual(got[i], want)

    def test_large_batches_run_fast(self):
        import time

        rng = np.random.default_rng(6)
        scores = rng.uniform(size=3000); embeddings = rng.normal(size=(3000, 64)); tests = rng.normal(size=(2000, 64))
        start = time.time()
        rlcp_thresholds(scores, embeddings, tests[:256], 0.1, 8.0, rng.normal(size=(256, 64)))
        self.assertLess(time.time() - start, 5.0)


if __name__ == "__main__":
    unittest.main()