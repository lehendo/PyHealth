"""Top-k score (Angelopoulos et al. 2021): only the rank of a class counts.

    S(x, k) = rank(x, k) - 1 + U

Checked against a scalar reference, against the paper's fixed top-k* sets when
randomization is off, against exact finite-sample coverage, and through the
predictors that take ``score_type``.
"""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import BaseConformal, LABEL
from pyhealth.calib.predictionset.base_conformal import _query_quantile
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_conformity_scores,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.calib.randomness import RowStream
from tests.core.label_shift_test_utils import make_sample_dataset_and_model


def softmax_rows(rng, n, k, scale=1.5):
    z = rng.normal(0, scale, size=(n, k))
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ranks(p):
    return np.array([[1 + sum(row[j] > row[c] for j in range(len(row))) for c in range(len(row))] for row in p])


class TestTopKScore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.probs = softmax_rows(self.rng, 200, 6)

    def test_it_is_a_supported_score_type(self):
        self.assertIn("topk", SUPPORTED_SCORE_TYPES)

    def test_without_randomization_the_score_is_the_rank(self):
        scores = all_class_nc_scores(self.probs, "topk", randomize=False)
        np.testing.assert_array_equal(scores, ranks(self.probs))

    def test_randomized_score_is_rank_minus_one_plus_one_draw_per_row(self):
        scores = all_class_nc_scores(self.probs, "topk", rng=RowStream(4))
        u = scores - (ranks(self.probs) - 1)
        self.assertTrue(np.all((u >= 0) & (u < 1)))
        np.testing.assert_allclose(u, np.repeat(u[:, :1], 6, axis=1))
        self.assertGreater(u[:, 0].std(), 0.2)

    def test_probability_values_do_not_matter_only_their_order(self):
        sharpened = self.probs**3 / (self.probs**3).sum(1, keepdims=True)
        np.testing.assert_array_equal(
            all_class_nc_scores(self.probs, "topk", rng=RowStream(1)),
            all_class_nc_scores(sharpened, "topk", rng=RowStream(1)),
        )

    def test_batch_size_does_not_change_the_scores(self):
        whole = all_class_nc_scores(self.probs, "topk", rng=RowStream(2))
        first = all_class_nc_scores(self.probs[:7], "topk", rng=RowStream(2))
        np.testing.assert_array_equal(whole[:7], first)

    def test_tied_classes_are_ranked_in_random_order(self):
        tied = np.full((3000, 3), 1 / 3)
        scores = all_class_nc_scores(tied, "topk", rng=RowStream(3))
        first = np.bincount(scores.argmin(1), minlength=3) / 3000
        np.testing.assert_allclose(first, 1 / 3, atol=0.04)

    def test_calibration_scores_come_from_the_calibration_stream(self):
        y = self.rng.integers(0, 6, len(self.probs))
        got = true_class_nc_scores(self.probs, y, "topk", rng=RowStream(9))
        rows = np.arange(len(y))
        cal = all_class_nc_scores(self.probs, "topk", rng=RowStream(9), stream="cal")[rows, y]
        inf = all_class_nc_scores(self.probs, "topk", rng=RowStream(9), stream="inf")[rows, y]
        np.testing.assert_array_equal(got, cal)
        self.assertFalse(np.array_equal(got, inf))

    def test_conformity_is_one_minus_nonconformity(self):
        np.testing.assert_allclose(
            all_class_conformity_scores(self.probs, "topk", rng=RowStream(5)),
            1.0 - all_class_nc_scores(self.probs, "topk", rng=RowStream(5)),
        )


class TestTopKSets(unittest.TestCase):
    def simulate(self, randomize, alpha=0.2, trials=300, n=99, k=6):
        covered, sizes = [], []
        for t in range(trials):
            rng = np.random.default_rng(t)
            p = softmax_rows(rng, n + 200, k)
            y = (rng.uniform(size=(n + 200, 1)) > p.cumsum(1)).sum(1).clip(0, k - 1)
            stream = RowStream(t)
            cal = true_class_nc_scores(p[:n], y[:n], "topk", rng=stream, randomize=randomize)
            q = _query_quantile(cal, alpha)
            sets = all_class_nc_scores(p[n:], "topk", rng=stream, randomize=randomize) <= q
            covered.append(sets[np.arange(200), y[n:]].mean())
            sizes.append(sets.sum(1))
        return np.mean(covered), np.concatenate(sizes)

    def test_unrandomized_sets_are_the_paper_top_k_star(self):
        rng = np.random.default_rng(1)
        p = softmax_rows(rng, 100, 6)
        y = rng.integers(0, 6, 100)
        cal = true_class_nc_scores(p, y, "topk", randomize=False)
        k_star = int(_query_quantile(cal, 0.2))
        # the paper's k*: smallest k covering ceil((n+1)(1-alpha)) calibration points
        need = int(np.ceil(101 * 0.8))
        self.assertEqual(k_star, next(k for k in range(1, 7) if (cal <= k).sum() >= need))
        sets = all_class_nc_scores(p, "topk", randomize=False) <= k_star
        np.testing.assert_array_equal(sets.sum(1), np.full(100, k_star))
        np.testing.assert_array_equal(sets, ranks(p) <= k_star)

    def test_randomized_coverage_is_exact_and_sizes_differ_by_at_most_one(self):
        coverage, sizes = self.simulate(True)
        self.assertAlmostEqual(coverage, np.ceil(0.8 * 100) / 100, delta=0.01)
        self.assertLess(self.simulate(True, trials=1)[1].max() - self.simulate(True, trials=1)[1].min(), 2)

    def test_unrandomized_coverage_is_conservative(self):
        self.assertGreaterEqual(self.simulate(False)[0], 0.8)
        self.assertGreater(self.simulate(False)[0], self.simulate(True)[0])


class TestPredictors(unittest.TestCase):
    def test_base_conformal_and_label_build_rank_prefix_sets(self):
        dataset, model = make_sample_dataset_and_model()
        for build in (
            lambda: BaseConformal(model, alpha=0.2, score_type="topk", random_state=0),
            lambda: LABEL(model, 0.2, score_type="topk", random_state=0),
        ):
            method = build()
            method.calibrate(cal_dataset=dataset)
            method.eval()
            from pyhealth.datasets import get_dataloader

            batch = next(iter(get_dataloader(dataset, batch_size=8, shuffle=False)))
            with torch.no_grad():
                out = method(**batch)
            probs, sets = out["y_prob"].numpy(), out["y_predset"].numpy().astype(bool)
            order = np.argsort(-probs, axis=1)
            along = np.take_along_axis(sets, order, axis=1)
            self.assertTrue(np.all(along[:, :-1] >= along[:, 1:]))  # a prefix of the ranking


if __name__ == "__main__":
    unittest.main()
