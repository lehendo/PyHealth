"""The censoring-weighted set metrics of the CPBench competing-risks adapter."""

import unittest

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.adapters.competing_risks import cause_set_metrics
from pyhealth.calib.predictionset import CauseSetConformal
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MultinomialHazardCR


def _simulate(n, rng, a=1.5, c=0.5, rate_c=0.5, tstar=1.0):
    """Cause 1 hazard a * exp(0.8 x), cause 2 hazard c, exponential censoring independent of everything (the paper's design)."""
    x = rng.normal(size=n)
    l1 = a * np.exp(0.8 * x); lam = l1 + c
    T = rng.exponential(1 / lam); cause = np.where(rng.uniform(size=n) < l1 / lam, 1, 2); C = rng.exponential(1 / rate_c, size=n)
    p0 = np.exp(-lam * tstar)
    return x, T, cause, C, np.stack([p0, l1 / lam * (1 - p0), c / lam * (1 - p0)], axis=1)


class TestCauseSetMetrics(unittest.TestCase):
    def test_metrics_with_censoring_hand_checked(self):
        # horizon 2; subject 1 censored at 1 (label unknown), the others complete with labels 1, 0, 0
        duration, event = [3.0, 1.0, 0.5, 3.0], [0, 0, 1, 0]
        sets = np.array([[True, False], [True, True], [False, True], [True, False]])
        prob = np.array([[.8, .2], [.5, .5], [.4, .6], [.9, .1]])
        out = cause_set_metrics(duration, event, sets, prob, 2.0, ["coverage_ipcw", "coverage_complete", "accuracy_ipcw", "coverage_ipcw_label0", "coverage_ipcw_label1"])
        # Kaplan-Meier censoring curve: censorings at 1, 3, 3 among 4 at risk at 0.5, then: G(m) for m = 2, 0.5, 2 -> times before: 1 -> factor 1 - 1/3 = 2/3
        w = np.array([1 / (2 / 3), 0.0, 1.0, 1 / (2 / 3)])                                # subject 2 (censored at 1 < 2) has weight 0, subject 3 (m = 0.5) weight 1
        labels = np.array([0, 0, 1, 0])
        covered = sets[np.arange(4), labels]
        self.assertAlmostEqual(out["coverage_ipcw"], float((w * covered).sum() / 4), places=12)
        self.assertAlmostEqual(out["coverage_complete"], float(covered[[0, 2, 3]].mean()), places=12)
        self.assertAlmostEqual(out["accuracy_ipcw"], float((w * (prob.argmax(1) == labels)).sum() / 4), places=12)
        self.assertAlmostEqual(out["coverage_ipcw_label0"], float((w * (labels == 0) * covered).sum() / (w * (labels == 0)).sum()), places=12)
        self.assertAlmostEqual(out["coverage_ipcw_label1"], 1.0, places=12)                # the only label-1 subject (set {1}) is covered

    def test_metrics_reject_unknown_names(self):
        with self.assertRaises(ValueError):
            cause_set_metrics([1.0], [0], np.ones((1, 3), dtype=bool), np.ones((1, 3)) / 3, 1.0, ["nope"])

    def test_full_sets_cover_everything_under_the_estimated_weights(self):
        rng = np.random.default_rng(2); n = 4000
        _, T, cause, C, _ = _simulate(n, rng)
        duration, event = np.minimum(T, C), np.where(T <= C, cause, 0)
        out = cause_set_metrics(duration, event, np.ones((n, 3), dtype=bool), np.full((n, 3), 1 / 3), 1.0, ["coverage_ipcw", "full_rate"])
        self.assertAlmostEqual(out["coverage_ipcw"], 1.0, delta=0.02)                       # the weights sum to about n, so coverage of everything is about 1
        self.assertEqual(out["full_rate"], 1.0)


class TestPredictorWithMetrics(unittest.TestCase):
    def _dataset(self, n, rng, **design):
        x, T, cause, C, _ = _simulate(n, rng, **design)
        duration, event = np.minimum(T, C), np.where(T <= C, cause, 0)
        samples = [{"patient_id": f"p{i}", "features": [float(x[i])], "duration": [float(max(duration[i], 1e-3))], "event": [float(event[i])]} for i in range(n)]
        return create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}, in_memory=True)

    def _model(self, train):
        torch.manual_seed(0)
        model = MultinomialHazardCR(train, num_causes=2, horizon=1.0, hidden_dims=(), num_intervals=10)
        rows = [train[i] for i in range(len(train))]
        batch = {"features": torch.stack([torch.as_tensor(r["features"], dtype=torch.float32) for r in rows]),
                 "duration": torch.stack([torch.as_tensor(r["duration"], dtype=torch.float32).reshape(-1)[0] for r in rows]),
                 "event": torch.stack([torch.as_tensor(r["event"], dtype=torch.float32).reshape(-1)[0] for r in rows])}
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(250):
            optimizer.zero_grad(); model(**batch)["loss"].backward(); optimizer.step()
        return model.eval()

    def test_end_to_end_coverage_under_the_ipcw_estimate_and_set_membership(self):
        rng = np.random.default_rng(3)
        train, cal, test = self._dataset(3000, rng), self._dataset(2000, rng), self._dataset(6000, rng)
        model = self._model(train)
        predictor = CauseSetConformal(model, alpha=0.1)
        with self.assertRaises(RuntimeError):
            predictor(features=torch.zeros(2, 1), duration=torch.ones(2), event=torch.zeros(2))
        predictor.calibrate(cal, train)
        self.assertTrue(np.isfinite(predictor.q_hat)); self.assertGreater(predictor.num_complete, 0)
        rows = [test[i] for i in range(len(test))]
        batch = {"features": torch.stack([torch.as_tensor(r["features"], dtype=torch.float32) for r in rows]),
                 "duration": torch.stack([torch.as_tensor(r["duration"], dtype=torch.float32).reshape(-1)[0] for r in rows]),
                 "event": torch.stack([torch.as_tensor(r["event"], dtype=torch.float32).reshape(-1)[0] for r in rows])}
        with torch.no_grad():
            out = predictor(**batch)
        np.testing.assert_array_equal(out["y_set"].numpy(), ((1.0 - out["y_prob"]) <= predictor.q_hat).numpy())
        metrics = cause_set_metrics(batch["duration"].numpy(), batch["event"].numpy(), out["y_set"].numpy(), out["y_prob"].numpy(), 1.0, ["coverage_ipcw", "mean_set_size"])
        self.assertGreater(metrics["coverage_ipcw"], 0.87); self.assertLess(metrics["coverage_ipcw"], 0.93)
        self.assertGreaterEqual(metrics["mean_set_size"], 1.0)


if __name__ == "__main__":
    unittest.main()
