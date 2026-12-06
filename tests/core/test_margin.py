"""Margin nonconformity score (Papadopoulos, Vovk and Gammerman 2007).

S(x, k) = max_{j != k} pi(x, j) - pi(x, k). The score is deterministic, negative
for a clear winner, and any nonconformity score keeps split conformal coverage
valid, so coverage must equal the exact finite-sample value.
"""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset import LABEL, BaseConformal
from pyhealth.calib.predictionset.base_conformal import _query_quantile
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_conformity_scores,
    all_class_nc_scores,
    true_class_conformity_scores,
    true_class_nc_scores,
)
from pyhealth.calib.randomness import RowStream


def reference_margin(y_prob):
    """Scalar transcription of the definition."""
    n, k = y_prob.shape
    out = np.zeros((n, k))
    for i in range(n):
        for c in range(k):
            out[i, c] = max(y_prob[i, j] for j in range(k) if j != c) - y_prob[i, c]
    return out


def random_probs(n, k, seed):
    return np.random.default_rng(seed).dirichlet(np.full(k, 0.6), size=n)


class TestMarginScore(unittest.TestCase):
    def test_margin_is_a_supported_score_type(self):
        self.assertIn("margin", SUPPORTED_SCORE_TYPES)

    def test_worked_example(self):
        scores = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]]), score_type="margin"
        )
        np.testing.assert_allclose(scores, [[-0.5, 0.5, 0.6], [0.2, -0.2, 0.3]])

    def test_matches_the_scalar_definition(self):
        for k in (2, 3, 7):
            with self.subTest(classes=k):
                probs = random_probs(200, k, seed=k)
                np.testing.assert_allclose(
                    all_class_nc_scores(probs, "margin"), reference_margin(probs)
                )

    def test_ties_for_the_maximum(self):
        probs = np.array(
            [
                [0.4, 0.4, 0.2],  # two-way tie for the top
                [0.25, 0.25, 0.25, 0.25],  # everything tied
                [0.5, 0.3, 0.2],
            ],
            dtype=object,
        )
        for row in probs:
            row = np.asarray(row, dtype=float)[None, :]
            np.testing.assert_allclose(
                all_class_nc_scores(row, "margin"), reference_margin(row)
            )

    def test_two_classes_is_the_probability_difference(self):
        probs = np.array([[0.8, 0.2], [0.35, 0.65]])
        np.testing.assert_allclose(
            all_class_nc_scores(probs, "margin"),
            [[-0.6, 0.6], [0.3, -0.3]],
        )

    def test_the_top_class_scores_lowest_and_sets_are_nested(self):
        probs = random_probs(400, 6, seed=3)
        scores = all_class_nc_scores(probs, "margin")
        order = np.argsort(-probs, axis=1)
        ordered = np.take_along_axis(scores, order, axis=1)
        self.assertTrue((ordered[:, 0] < 0).all())
        self.assertTrue((np.diff(ordered, axis=1) >= -1e-12).all())

    def test_it_uses_no_randomness(self):
        probs = random_probs(50, 4, seed=4)
        plain = all_class_nc_scores(probs, "margin")
        np.testing.assert_array_equal(plain, all_class_nc_scores(probs, "margin", RowStream(1)))
        np.testing.assert_array_equal(
            plain, all_class_nc_scores(probs, "margin", RowStream(2), stream="cal")
        )
        np.testing.assert_array_equal(
            plain, all_class_nc_scores(probs, "margin", randomize=False)
        )

    def test_one_class_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least two classes"):
            all_class_nc_scores(np.ones((3, 1)), "margin")

    def test_true_class_and_conformity_variants(self):
        probs = random_probs(60, 4, seed=5)
        labels = np.random.default_rng(1).integers(0, 4, size=60)
        full = all_class_nc_scores(probs, "margin")
        np.testing.assert_allclose(
            true_class_nc_scores(probs, labels, "margin"), full[np.arange(60), labels]
        )
        np.testing.assert_allclose(
            all_class_conformity_scores(probs, "margin"), 1.0 - full
        )
        np.testing.assert_allclose(
            true_class_conformity_scores(probs, labels, "margin"),
            1.0 - full[np.arange(60), labels],
        )


class TestMarginCoverage(unittest.TestCase):
    def test_coverage_equals_the_exact_finite_sample_value(self):
        n_cal, n_test, alpha, trials = 200, 400, 0.1, 300
        exact = int(np.ceil((n_cal + 1) * (1 - alpha))) / (n_cal + 1)
        rng = np.random.default_rng(0)
        covered = []
        for _ in range(trials):
            probs = rng.dirichlet(np.full(5, 0.5), size=n_cal + n_test)
            labels = (probs.cumsum(axis=1) > rng.random((len(probs), 1))).argmax(axis=1)
            cal_scores = true_class_nc_scores(probs[:n_cal], labels[:n_cal], "margin")
            threshold = _query_quantile(cal_scores, alpha)
            included = all_class_nc_scores(probs[n_cal:], "margin") <= threshold
            covered.append(included[np.arange(n_test), labels[n_cal:]].mean())
        self.assertAlmostEqual(float(np.mean(covered)), exact, delta=0.004)


class _Stub(torch.nn.Module):
    mode = "multiclass"
    device = "cpu"

    def forward(self, x=None, y=None, **kwargs):
        return {"y_prob": x, "y_true": y}


class TestPredictorsAcceptMargin(unittest.TestCase):
    def _fit(self, cls, module, probs, labels):
        patched = mock.patch.object(
            module, "prepare_numpy_dataset", return_value={"y_prob": probs, "y_true": labels}
        )
        with patched:
            predictor = cls(_Stub(), alpha=0.1, score_type="margin")
            predictor.calibrate(cal_dataset=None)
        predictor.eval()
        return predictor

    def test_base_conformal_and_label_cover_at_the_target_level(self):
        import pyhealth.calib.predictionset.base_conformal as bc_mod
        import pyhealth.calib.predictionset.label as label_mod

        rng = np.random.default_rng(7)
        probs = rng.dirichlet(np.full(4, 0.5), size=3000).astype(np.float32)
        labels = (probs.cumsum(axis=1) > rng.random((3000, 1))).argmax(axis=1)
        cal, test = slice(0, 1500), slice(1500, None)
        for cls, module in ((BaseConformal, bc_mod), (LABEL, label_mod)):
            with self.subTest(predictor=cls.__name__):
                predictor = self._fit(cls, module, probs[cal], labels[cal])
                sets = predictor(x=torch.tensor(probs[test]))["y_predset"].numpy()
                coverage = sets[np.arange(len(sets)), labels[test]].mean()
                self.assertGreaterEqual(coverage, 0.9 - 0.03)


if __name__ == "__main__":
    unittest.main()
