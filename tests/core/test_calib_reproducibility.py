"""Reproducibility and input validation of the prediction-set predictors.

Randomized scores (APS) must give the same sets for the same data and seed,
whatever the batch size and however many passes were made; ``alpha`` must be
validated the same way by every predictor; and the split-conformal rank must
be exact.
"""

import unittest
from unittest import mock

import numpy as np
import torch

import pyhealth.calib.predictionset.base_conformal as bc_mod
import pyhealth.calib.predictionset.group_conditional as gc_mod
import pyhealth.calib.predictionset.label as label_mod
import pyhealth.calib.predictionset.rc3p as rc3p_mod
from pyhealth.calib.predictionset import LABEL, RC3P, BaseConformal
from pyhealth.calib.predictionset.scores import all_class_nc_scores
from pyhealth.calib.randomness import RowStream
from pyhealth.calib.utils import check_class_alpha, normalize_alpha


class _Stub(torch.nn.Module):
    """Stands in for a trained model: ``x`` already holds the probabilities."""

    mode = "multiclass"
    device = "cpu"

    def forward(self, x=None, y=None, **kwargs):
        return {"y_prob": x, "y_true": y}


def _data(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, k)) * 2
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = (probs.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    return probs.astype(np.float32), labels


def _calibrated(cls, module, alpha, calibration, **kwargs):
    probs, labels = calibration
    patched = mock.patch.object(
        module, "prepare_numpy_dataset", return_value={"y_prob": probs, "y_true": labels}
    )
    with patched:
        predictor = cls(_Stub(), alpha=alpha, **kwargs)
        predictor.calibrate(cal_dataset=None)
    return predictor


def _sets(predictor, probs, batch_size):
    predictor.eval()  # Trainer.inference() always does this first
    parts = [
        predictor(x=torch.tensor(probs[i : i + batch_size]))["y_predset"].numpy()
        for i in range(0, len(probs), batch_size)
    ]
    return np.concatenate(parts)


CASES = [(BaseConformal, bc_mod), (LABEL, label_mod), (RC3P, rc3p_mod)]


class TestRowStream(unittest.TestCase):
    def test_draws_do_not_depend_on_batching(self):
        whole = RowStream(7).draw(1000, 4, "inf")
        stream = RowStream(7)
        pieces = np.vstack([stream.draw(k, 4, "inf") for k in (1, 9, 90, 400, 500)])
        np.testing.assert_array_equal(whole, pieces)

    def test_streams_seeds_and_reset(self):
        a = RowStream(7).draw(200, 3, "inf")
        self.assertFalse(np.array_equal(a, RowStream(7).draw(200, 3, "cal")))
        self.assertFalse(np.array_equal(a, RowStream(8).draw(200, 3, "inf")))
        stream = RowStream(7)
        stream.draw(50, 3, "inf")
        stream.reset("inf")
        np.testing.assert_array_equal(stream.draw(200, 3, "inf"), a)

    def test_draws_are_uniform(self):
        draws = RowStream(3).draw(20000, 4, "inf")
        self.assertTrue(0.0 <= draws.min() and draws.max() < 1.0)
        self.assertAlmostEqual(draws.mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(draws.var(), 1 / 12, delta=0.003)
        self.assertLess(np.abs(np.corrcoef(draws.T) - np.eye(4)).max(), 0.03)

    def test_delegates_generator_methods_and_cal_reset_replays_them(self):
        stream = RowStream(3)
        first = stream.permutation(10)
        self.assertEqual(sorted(first.tolist()), list(range(10)))
        stream.reset("cal")
        np.testing.assert_array_equal(stream.permutation(10), first)

    def test_aps_scores_accept_a_stream_and_a_plain_generator(self):
        probs = _data(50)[0]
        streamed = all_class_nc_scores(probs, "aps", RowStream(1))
        legacy = all_class_nc_scores(probs, "aps", np.random.default_rng(1))
        self.assertEqual(streamed.shape, legacy.shape)


class TestApsReproducibility(unittest.TestCase):
    def setUp(self):
        self.cal = _data(400, seed=5)
        self.test = _data(300, seed=6)[0]

    def test_sets_do_not_depend_on_batch_size(self):
        for cls, module in CASES:
            with self.subTest(cls=cls.__name__):
                sets = [
                    _sets(
                        _calibrated(cls, module, 0.1, self.cal, score_type="aps", random_state=7),
                        self.test,
                        batch_size,
                    )
                    for batch_size in (1, 16, 300)
                ]
                np.testing.assert_array_equal(sets[0], sets[1])
                np.testing.assert_array_equal(sets[0], sets[2])

    def test_repeated_inference_on_one_predictor_agrees(self):
        for cls, module in CASES:
            with self.subTest(cls=cls.__name__):
                predictor = _calibrated(cls, module, 0.1, self.cal, score_type="aps", random_state=7)
                np.testing.assert_array_equal(
                    _sets(predictor, self.test, 64), _sets(predictor, self.test, 64)
                )

    def test_calibrating_twice_gives_identical_thresholds(self):
        probs, labels = self.cal
        for cls, module in CASES:
            with self.subTest(cls=cls.__name__):
                predictor = cls(_Stub(), alpha=0.1, score_type="aps", random_state=7)
                with mock.patch.object(
                    module, "prepare_numpy_dataset", return_value={"y_prob": probs, "y_true": labels}
                ):
                    predictor.calibrate(cal_dataset=None)
                    first = predictor.t.clone()
                    predictor.calibrate(cal_dataset=None)
                torch.testing.assert_close(predictor.t, first)

    def test_raps_is_as_reproducible_as_aps(self):
        for cls, module in CASES:
            with self.subTest(cls=cls.__name__):
                sets = [
                    _sets(
                        _calibrated(cls, module, 0.1, self.cal, score_type="raps", random_state=7),
                        self.test,
                        batch_size,
                    )
                    for batch_size in (1, 16, 300)
                ]
                np.testing.assert_array_equal(sets[0], sets[1])
                np.testing.assert_array_equal(sets[0], sets[2])
                predictor = _calibrated(cls, module, 0.1, self.cal, score_type="raps", random_state=7)
                np.testing.assert_array_equal(
                    _sets(predictor, self.test, 64), _sets(predictor, self.test, 64)
                )

    def test_a_different_seed_changes_the_randomized_sets(self):
        a = _sets(_calibrated(BaseConformal, bc_mod, 0.1, self.cal, score_type="aps", random_state=1), self.test, 64)
        b = _sets(_calibrated(BaseConformal, bc_mod, 0.1, self.cal, score_type="aps", random_state=2), self.test, 64)
        self.assertFalse(np.array_equal(a, b))

    def test_reset_randomness_rewinds_a_pass_made_without_eval(self):
        predictor = _calibrated(BaseConformal, bc_mod, 0.1, self.cal, score_type="aps", random_state=7)
        run = lambda: np.concatenate(  # noqa: E731
            [predictor(x=torch.tensor(self.test[i : i + 50]))["y_predset"].numpy() for i in range(0, 300, 50)]
        )
        predictor.reset_randomness()
        first = run()
        predictor.reset_randomness()
        np.testing.assert_array_equal(run(), first)


class TestAlphaValidation(unittest.TestCase):
    def test_numpy_scalars_select_marginal_calibration(self):
        cal = _data(200, seed=1)
        for cls, module in ((BaseConformal, bc_mod), (LABEL, label_mod)):
            for alpha in (0.1, np.float32(0.1), np.float64(0.1), np.array(0.1)):
                with self.subTest(cls=cls.__name__, alpha=type(alpha).__name__):
                    predictor = _calibrated(cls, module, alpha, cal)
                    self.assertEqual(predictor.t.ndim, 0)

    def test_invalid_alpha_is_rejected(self):
        for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), [0.1, 1.0], [[0.1]], []):
            with self.subTest(alpha=bad):
                with self.assertRaises(ValueError):
                    normalize_alpha(bad)
        with self.assertRaises(TypeError):
            normalize_alpha(True)

    def test_class_alpha_length_is_checked_by_label_and_base(self):
        cal = _data(200, k=5, seed=1)
        for cls, module in ((BaseConformal, bc_mod), (LABEL, label_mod)):
            for wrong in ([0.1, 0.1], [0.1] * 7):
                with self.subTest(cls=cls.__name__, length=len(wrong)):
                    with self.assertRaises(ValueError):
                        _calibrated(cls, module, wrong, cal)
        predictor = _calibrated(LABEL, label_mod, [0.1] * 5, cal)
        self.assertEqual(tuple(predictor.t.shape), (5,))
        check_class_alpha(0.1, 5)  # scalars are always fine


class TestQuantileRank(unittest.TestCase):
    def test_rank_is_exact_where_floating_point_used_to_overshoot(self):
        # (1 - 0.059) * 1000 and (1 - 0.172) * 250 evaluate a hair above an
        # integer, which used to push the rank up by one.
        for alpha, n, rank in ((0.059, 999, 941), (0.172, 249, 207), (0.174, 499, 413)):
            with self.subTest(alpha=alpha, n=n):
                scores = np.arange(1, n + 1, dtype=float)
                self.assertEqual(bc_mod._query_quantile(scores, alpha), float(rank))

    def test_standard_ranks_and_edge_cases(self):
        self.assertEqual(bc_mod._query_quantile(np.arange(1.0, 20.0), 0.1), 18.0)
        # N < 1/alpha - 1 = 9 means the rank exceeds N, so every class is kept.
        self.assertEqual(bc_mod._query_quantile(np.arange(1.0, 9.0), 0.1), np.inf)
        self.assertEqual(bc_mod._query_quantile(np.arange(1.0, 10.0), 0.1), 9.0)
        self.assertEqual(bc_mod._query_quantile(np.array([]), 0.1), np.inf)

    def test_group_conditional_shares_the_same_quantile_function(self):
        self.assertIs(gc_mod._query_quantile, bc_mod._query_quantile)


class TestCoverageThroughTheClasses(unittest.TestCase):
    def test_marginal_coverage_matches_the_exact_split_conformal_value(self):
        n, m, alpha, trials = 100, 300, 0.1, 250
        expected = np.ceil((n + 1) * (1 - alpha)) / (n + 1)
        for score_type in ("threshold", "aps", "raps"):
            with self.subTest(score_type=score_type):
                covered = []
                for trial in range(trials):
                    probs, labels = _data(n + m, seed=1000 + trial)
                    predictor = _calibrated(
                        BaseConformal, bc_mod, alpha, (probs[:n], labels[:n]),
                        score_type=score_type, random_state=trial,
                    )
                    sets = _sets(predictor, probs[n:], 64)
                    covered.append(sets[np.arange(m), labels[n:]].mean())
                self.assertAlmostEqual(float(np.mean(covered)), expected, delta=0.012)


if __name__ == "__main__":
    unittest.main()
