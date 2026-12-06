"""GroupConditionalConformal on binary models."""

import unittest
import warnings

import numpy as np
import torch

from pyhealth.calib.predictionset.group_conditional import GroupConditionalConformal


class BinaryModel(torch.nn.Module):
    """Returns the probability of the positive label as a column, as PyHealth binary models do."""

    mode = "binary"

    def forward(self, **kwargs):
        p = kwargs["x"].reshape(-1, 1)
        out = {"y_prob": p, "logit": torch.logit(p.clamp(1e-6, 1 - 1e-6))}
        if "y" in kwargs:
            out["y_true"] = kwargs["y"].reshape(-1, 1).float()
        return out


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    groups = rng.choice(["a", "b"], size=n)
    p = rng.uniform(0.02, 0.98, size=n)
    sharpness = np.where(groups == "a", 1.0, 0.35)  # group b: the score says less
    y = (rng.uniform(size=n) < 0.5 + sharpness * (p - 0.5)).astype(np.int64)
    return p, y, groups


class TestBinaryGroupConditional(unittest.TestCase):
    def test_binary_model_is_accepted(self):
        conf = GroupConditionalConformal(BinaryModel())
        self.assertEqual(conf.mode, "binary")

    def test_scores_as_a_column_or_a_vector_equal_two_columns(self):
        p, y, groups = make_data()
        results = []
        for scores in (p, p[:, None], np.stack([1 - p, p], axis=1)):
            conf = GroupConditionalConformal(BinaryModel(), alpha=0.1)
            conf.calibrate(scores=scores, labels=y, groups=groups)
            results.append((dict(conf.q_hat), conf.q_hat_marginal))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_per_group_coverage_is_close_to_target(self):
        p, y, groups = make_data(n=4000, seed=1)
        half = len(p) // 2
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.1)
        conf.calibrate(scores=p[:half], labels=y[:half], groups=groups[:half])
        out = conf(y_prob=torch.tensor(p[half:]), subgroup=groups[half:])
        sets = out["y_predset"].numpy()
        self.assertEqual(sets.shape, (len(p) - half, 2))
        covered = sets[np.arange(len(sets)), y[half:]]
        for group in ("a", "b"):
            rate = covered[groups[half:] == group].mean()
            self.assertGreaterEqual(rate, 0.9 - 0.04, group)

    def test_group_thresholds_differ_when_the_groups_differ(self):
        p, y, groups = make_data(n=4000, seed=2)
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.1)
        conf.calibrate(scores=p, labels=y, groups=groups)
        self.assertGreater(abs(conf.q_hat["a"] - conf.q_hat["b"]), 0.02)

    def test_model_path_returns_native_binary_outputs(self):
        p, y, groups = make_data(n=300, seed=3)
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.2)
        conf.calibrate(scores=p, labels=y, groups=groups)
        x = torch.tensor(p[:10], dtype=torch.float32)
        out = conf(x=x, y=torch.tensor(y[:10]), subgroup=groups[:10])
        self.assertEqual(tuple(out["y_prob"].shape), (10, 1))  # native probability of label 1
        self.assertTrue(torch.allclose(out["y_prob"].flatten(), x))
        self.assertEqual(tuple(out["y_predset"].shape), (10, 2))
        self.assertEqual(out["y_true"].flatten().tolist(), y[:10].astype(float).tolist())

    def test_model_path_without_labels(self):
        p, y, groups = make_data(n=300, seed=4)
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.2)
        conf.calibrate(scores=p, labels=y, groups=groups)
        out = conf(x=torch.tensor(p[:5], dtype=torch.float32), subgroup=groups[:5])
        self.assertNotIn("y_true", out)
        self.assertEqual(tuple(out["y_predset"].shape), (5, 2))

    def test_probabilities_given_directly_as_a_column(self):
        p, y, groups = make_data(n=200, seed=5)
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.2)
        conf.calibrate(scores=p, labels=y, groups=groups)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = conf(y_prob=torch.tensor(p[:6]).reshape(-1, 1), subgroup=groups[:6])
        self.assertEqual(tuple(out["y_predset"].shape), (6, 2))

    def test_multiclass_model_still_rejects_a_single_column(self):
        class Multi(BinaryModel):
            mode = "multiclass"

        conf = GroupConditionalConformal(Multi())
        with self.assertRaises(ValueError):
            conf.calibrate(scores=np.array([0.2, 0.8]), labels=np.array([0, 1]), groups=np.array(["a", "b"]))

    def test_unseen_group_falls_back_to_the_marginal_threshold(self):
        p, y, groups = make_data(n=200, seed=6)
        conf = GroupConditionalConformal(BinaryModel(), alpha=0.2)
        conf.calibrate(scores=p, labels=y, groups=groups)
        with self.assertWarns(UserWarning):
            out = conf(y_prob=torch.tensor(p[:3]), subgroup=np.array(["new"] * 3))
        self.assertEqual(tuple(out["y_predset"].shape), (3, 2))


if __name__ == "__main__":
    unittest.main()
