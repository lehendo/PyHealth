"""SAPS (Sorted Adaptive Prediction Sets, Huang et al. 2024, Eq. 10).

The score keeps only the maximum probability and the label ranking:

    S(x, k) = U * pi_max(x)                           if rank(x, k) == 1
    S(x, k) = pi_max(x) + (rank(x, k) - 2 + U) * lam  otherwise

with U ~ Uniform(0,1) drawn once per row. These tests check it against a
scalar reference of that definition, against the properties the paper relies
on, against exact finite-sample coverage, and check that every predictor
forwards ``saps_lambda`` to its score calls.
"""

import importlib
import inspect
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.calib.predictionset import (
    LABEL,
    RC3P,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
    GroupConditionalConformal,
    LabelShift,
    NeighborhoodLabel,
)
from pyhealth.calib.predictionset.base_conformal import _query_quantile
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_conformity_scores,
    all_class_nc_scores,
    true_class_conformity_scores,
    true_class_nc_scores,
)
from pyhealth.calib.randomness import RowStream
from tests.core.label_shift_test_utils import make_sample_dataset_and_model

PREDICTORS = (
    LABEL,
    RC3P,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
    GroupConditionalConformal,
    LabelShift,
    NeighborhoodLabel,
)


def reference_saps(y_prob, u, lam):
    """Scalar transcription of Eq. 10, one row and one class at a time."""
    n, k = y_prob.shape
    out = np.zeros((n, k))
    for i in range(n):
        order = sorted(range(k), key=lambda c: -y_prob[i, c])
        pi_max = y_prob[i].max()
        for rank, c in enumerate(order, start=1):
            out[i, c] = (
                u[i] * pi_max if rank == 1 else pi_max + (rank - 2 + u[i]) * lam
            )
    return out


def random_probs(n, k, seed):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.full(k, 0.6), size=n)
    return probs


class TestSapsScore(unittest.TestCase):
    def test_saps_is_a_supported_score_type(self):
        self.assertIn("saps", SUPPORTED_SCORE_TYPES)

    def test_worked_example_without_randomization(self):
        scores = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]),
            score_type="saps",
            randomize=False,
            saps_lambda=0.1,
        )
        np.testing.assert_allclose(scores, [[0.7, 0.8, 0.9]])

    def test_matches_the_scalar_reference_for_randomized_scores(self):
        for lam in (0.0, 0.02, 0.1, 0.6):
            with self.subTest(lam=lam):
                probs = random_probs(300, 6, seed=3)
                n, k = probs.shape
                u = RowStream(11).draw(n, k + 1, "inf")[:, k]
                got = all_class_nc_scores(
                    probs, "saps", RowStream(11), saps_lambda=lam
                )
                np.testing.assert_allclose(got, reference_saps(probs, u, lam))

    def test_true_class_scores_use_the_calibration_stream(self):
        probs = random_probs(200, 5, seed=4)
        labels = np.random.default_rng(1).integers(0, 5, size=200)
        n, k = probs.shape
        u = RowStream(5).draw(n, k + 1, "cal")[:, k]
        got = true_class_nc_scores(
            probs, labels, "saps", RowStream(5), saps_lambda=0.2
        )
        expected = reference_saps(probs, u, 0.2)[np.arange(n), labels]
        np.testing.assert_allclose(got, expected)

    def test_conformity_scores_are_one_minus_nonconformity(self):
        probs = random_probs(50, 4, seed=6)
        labels = np.zeros(50, dtype=int)
        np.testing.assert_allclose(
            all_class_conformity_scores(probs, "saps", RowStream(2), saps_lambda=0.3),
            1.0 - all_class_nc_scores(probs, "saps", RowStream(2), saps_lambda=0.3),
        )
        np.testing.assert_allclose(
            true_class_conformity_scores(
                probs, labels, "saps", RowStream(2), saps_lambda=0.3
            ),
            1.0
            - true_class_nc_scores(probs, labels, "saps", RowStream(2), saps_lambda=0.3),
        )

    def test_only_the_maximum_and_the_ranking_matter(self):
        # Same maximum and same ordering, different tails: identical scores.
        scores = all_class_nc_scores(
            np.array([[0.5, 0.3, 0.2], [0.5, 0.45, 0.05]]),
            "saps",
            randomize=False,
            saps_lambda=0.1,
        )
        np.testing.assert_allclose(scores[0], scores[1])

    def test_scores_increase_with_rank_so_sets_are_nested(self):
        probs = random_probs(400, 7, seed=8)
        scores = all_class_nc_scores(probs, "saps", RowStream(9), saps_lambda=0.1)
        ordered = np.take_along_axis(scores, np.argsort(-probs, axis=1), axis=1)
        self.assertTrue((np.diff(ordered, axis=1) >= -1e-12).all())

    def test_zero_lambda_gives_every_lower_rank_the_maximum(self):
        probs = random_probs(100, 5, seed=10)
        scores = all_class_nc_scores(
            probs, "saps", randomize=False, saps_lambda=0.0
        )
        top = probs.max(axis=1)
        for row, maximum in zip(scores, top):
            self.assertEqual(int((np.isclose(row, maximum)).sum()), 5)

    def test_ties_get_distinct_ranks_and_are_reproducible(self):
        flat = np.full((3, 4), 0.25)
        first = all_class_nc_scores(flat, "saps", RowStream(1), saps_lambda=0.1)
        again = all_class_nc_scores(flat, "saps", RowStream(1), saps_lambda=0.1)
        np.testing.assert_array_equal(first, again)
        for row in first:
            self.assertEqual(len(np.unique(np.round(row, 12))), 4)

    def test_tied_classes_get_uniformly_random_ranks(self):
        # Equal probabilities must be ranked in random order, not by class index.
        rows = np.full((4000, 4), 0.25)
        scores = all_class_nc_scores(
            rows, "saps", RowStream(0), randomize=False, saps_lambda=0.1
        )
        ranks = np.rint((scores - 0.25) / 0.1).astype(int) + 1
        self.assertTrue((np.sort(ranks, axis=1) == np.arange(1, 5)).all())
        counts = np.bincount(ranks[:, 0], minlength=5)[1:]
        self.assertTrue((np.abs(counts - 1000) < 120).all(), counts)

    def test_batch_size_does_not_change_the_scores(self):
        probs = random_probs(53, 5, seed=12)
        full = all_class_nc_scores(probs, "saps", RowStream(7), saps_lambda=0.1)
        stream = RowStream(7)
        parts = [
            all_class_nc_scores(probs[i : i + 7], "saps", stream, saps_lambda=0.1)
            for i in range(0, 53, 7)
        ]
        np.testing.assert_array_equal(np.concatenate(parts), full)

    def test_lambda_validation_applies_only_to_saps(self):
        probs = random_probs(5, 3, seed=1)
        for bad, error in (
            (-0.1, ValueError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (True, TypeError),
            ("0.1", TypeError),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(error):
                    all_class_nc_scores(probs, "saps", RowStream(0), saps_lambda=bad)
        # Other score types never look at saps_lambda.
        all_class_nc_scores(probs, "threshold", saps_lambda=-5)
        all_class_nc_scores(probs, "aps", RowStream(0), saps_lambda="x")


class TestSapsCoverage(unittest.TestCase):
    def test_coverage_equals_the_exact_finite_sample_value(self):
        # Randomized SAPS scores are continuous, so split-conformal coverage is
        # exactly ceil((n + 1)(1 - alpha)) / (n + 1) when the model is calibrated.
        n_cal, n_test, alpha, trials = 200, 400, 0.1, 300
        exact = int(np.ceil((n_cal + 1) * (1 - alpha))) / (n_cal + 1)
        rng = np.random.default_rng(0)
        covered = []
        for trial in range(trials):
            probs = rng.dirichlet(np.full(5, 0.5), size=n_cal + n_test)
            labels = (probs.cumsum(axis=1) > rng.random((len(probs), 1))).argmax(axis=1)
            cal, test = slice(0, n_cal), slice(n_cal, None)
            stream = RowStream(1000 + trial)
            cal_scores = true_class_nc_scores(
                probs[cal], labels[cal], "saps", stream, saps_lambda=0.1
            )
            threshold = _query_quantile(cal_scores, alpha)
            test_scores = all_class_nc_scores(
                probs[test], "saps", stream, saps_lambda=0.1
            )
            included = test_scores <= threshold
            covered.append(included[np.arange(n_test), labels[test]].mean())
        self.assertAlmostEqual(float(np.mean(covered)), exact, delta=0.004)


class _ProbStub(torch.nn.Module):
    """Stands in for a trained model: ``x`` already holds the probabilities."""

    mode = "multiclass"
    device = "cpu"

    def forward(self, x=None, y=None, **kwargs):
        return {"y_prob": x, "y_true": y}


class TestBaseConformalAndRC3PForwarding(unittest.TestCase):
    """BaseConformal and RC3P must pass every score hyperparameter to their score calls."""

    PARAMS = dict(
        score_type="saps", raps_lambda=0.3, raps_kreg=2, saps_lambda=0.7, random_state=0
    )

    def _data(self, n=600, k=3, seed=21):
        rng = np.random.default_rng(seed)
        probs = rng.dirichlet(np.ones(k), size=n).astype(np.float32)
        labels = (probs.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
        return probs, labels

    def _spy(self, target, seen):
        module_name, name = target.rsplit(".", 1)
        real = getattr(importlib.import_module(module_name), name)

        def spy(*args, **kwargs):
            seen.append(
                (kwargs.get("raps_lambda"), kwargs.get("raps_kreg"), kwargs.get("saps_lambda"))
            )
            return real(*args, **kwargs)

        return patch(target, spy)

    def test_base_conformal_forwards_in_both_phases(self):
        probs, labels = self._data()
        module = "pyhealth.calib.predictionset.base_conformal"
        calibration, inference = [], []
        with self._spy(f"{module}.true_class_nc_scores", calibration), self._spy(
            f"{module}.all_class_nc_scores", inference
        ), patch(
            f"{module}.prepare_numpy_dataset",
            return_value={"y_prob": probs, "y_true": labels},
        ):
            predictor = BaseConformal(_ProbStub(), alpha=0.2, **self.PARAMS)
            predictor.calibrate(cal_dataset=object())
            predictor.eval()
            sets = predictor(x=torch.tensor(probs))["y_predset"]
        self.assertEqual(calibration, [(0.3, 2, 0.7)])
        self.assertEqual(inference, [(0.3, 2, 0.7)])
        self.assertEqual(tuple(sets.shape), probs.shape)

    def test_rc3p_forwards_when_calibrating(self):
        probs, labels = self._data()
        module = "pyhealth.calib.predictionset.rc3p"
        calibration = []
        with self._spy(f"{module}.true_class_nc_scores", calibration), patch(
            f"{module}.prepare_numpy_dataset",
            return_value={"y_prob": probs, "y_true": labels},
        ):
            predictor = RC3P(_ProbStub(), alpha=0.2, **self.PARAMS)
            predictor.calibrate(cal_dataset=object())
        self.assertEqual(calibration, [(0.3, 2, 0.7)])


class TestPredictorSignatures(unittest.TestCase):
    def test_every_predictor_that_takes_raps_also_takes_saps(self):
        for cls in PREDICTORS:
            with self.subTest(predictor=cls.__name__):
                params = inspect.signature(cls.__init__).parameters
                self.assertIn("raps_lambda", params)
                self.assertIn("saps_lambda", params)
                self.assertEqual(params["saps_lambda"].default, 0.1)


class TestPredictorSAPSForwarding(unittest.TestCase):
    """Each predictor must forward its configured saps_lambda to both the calibration-time and inference-time score
    calls. The score functions are spied on in each predictor's own
    module (the conformity variants for CovariateLabel and
    NeighborhoodLabel), while calibration data comes from a stubbed
    prepare step and inference from a stub model, mirroring the RC3P
    test above."""

    def _synthetic_probs(self, seed=21, n=600, k=3):
        rng = np.random.default_rng(seed)
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        return y_prob, y_true

    def _check(
        self, make_predictor, calibrate_fn, true_target, all_target,
        prepare_target,
    ):
        import importlib

        y_prob, y_true = self._synthetic_probs()
        rng = np.random.default_rng(7)
        cal_emb = rng.normal(size=(600, 4))
        train_emb = rng.normal(size=(50, 4))

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        predictor = make_predictor(model)
        seen = {"calibrate": [], "inference": []}

        true_mod_name, true_attr = true_target.rsplit(".", 1)
        all_mod_name, all_attr = all_target.rsplit(".", 1)
        real_true = getattr(
            importlib.import_module(true_mod_name), true_attr
        )
        real_all = getattr(importlib.import_module(all_mod_name), all_attr)

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(
                kwargs.get("saps_lambda")
            )
            return real_true(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(
                kwargs.get("saps_lambda")
            )
            return real_all(*args, **kwargs)

        class ProbStub(torch.nn.Module):
            def __init__(self, probs, embeddings):
                super().__init__()
                self._probs = torch.as_tensor(probs, dtype=torch.float32)
                self._embed = torch.as_tensor(
                    embeddings, dtype=torch.float64
                )
                self.mode = "multiclass"
                self.device = torch.device("cpu")

            def forward(self, **kwargs):
                return {"y_prob": self._probs, "embed": self._embed}

        with patch(true_target, spy_true), patch(all_target, spy_all), patch(
            prepare_target, side_effect=fake_prepare
        ):
            calibrate_fn(predictor, train_emb, cal_emb)
            predictor.model = ProbStub(y_prob, cal_emb)
            out = predictor.forward()
        self.assertTrue(seen["calibrate"], "no calibration score call seen")
        self.assertTrue(seen["inference"], "no inference score call seen")
        self.assertTrue(
            all(v == 0.5 for v in seen["calibrate"]),
            f"calibration calls got SAPS params {seen['calibrate']}",
        )
        self.assertTrue(
            all(v == 0.5 for v in seen["inference"]),
            f"inference calls got SAPS params {seen['inference']}",
        )
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))

    def test_label_forwards_saps_params(self):
        self._check(
            lambda model: LABEL(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object()
            ),
            "pyhealth.calib.predictionset.label.true_class_nc_scores",
            "pyhealth.calib.predictionset.label.all_class_nc_scores",
            "pyhealth.calib.predictionset.label.prepare_numpy_dataset",
        )

    def test_cluster_label_forwards_saps_params(self):
        self._check(
            lambda model: ClusterLabel(
                model=model,
                alpha=0.2,
                n_clusters=2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(),
                train_embeddings=train_emb,
                cal_embeddings=cal_emb,
            ),
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".prepare_numpy_dataset",
        )

    def test_neighborhood_label_forwards_saps_params(self):
        self._check(
            lambda model: NeighborhoodLabel(
                model=model,
                alpha=0.2,
                k_neighbors=50,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_embeddings=cal_emb
            ),
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".prepare_numpy_dataset",
        )

    def test_covariate_label_forwards_saps_params(self):
        self._check(
            lambda model: CovariateLabel(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_weights=np.ones(600)
            ),
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".prepare_numpy_dataset",
        )

    def test_label_shift_forwards_saps_params(self):
        # LabelShift calibrates with its own true_class_nc_scores call
        # and scores candidates through BaseConformal.forward, so the
        # inference spy targets the base_conformal module.
        self._check(
            lambda model: LabelShift(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=[None] * 600,
                target_label_dist=[0.5, 0.3, 0.2],
            ),
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.base_conformal"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".prepare_numpy_dataset",
        )

    def test_group_conditional_forwards_saps_params(self):
        y_prob, y_true = self._synthetic_probs()
        groups = np.array(["a", "b"] * 300)
        _, model = make_sample_dataset_and_model()
        predictor = GroupConditionalConformal(
            model=model,
            alpha=0.2,
            score_type="saps",
            saps_lambda=0.5,
            random_state=0,
        )
        seen = {"calibrate": [], "inference": []}

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(
                kwargs.get("saps_lambda")
            )
            return true_class_nc_scores(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(
                kwargs.get("saps_lambda")
            )
            return all_class_nc_scores(*args, **kwargs)

        with patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".true_class_nc_scores",
            spy_true,
        ), patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".all_class_nc_scores",
            spy_all,
        ):
            predictor.calibrate(scores=y_prob, labels=y_true, groups=groups)
            out = predictor.forward(
                y_prob=torch.as_tensor(y_prob, dtype=torch.float32),
                subgroup=groups,
            )

        self.assertEqual(seen["calibrate"], [0.5])
        self.assertEqual(seen["inference"], [0.5])
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))


if __name__ == "__main__":
    unittest.main()
