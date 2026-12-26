"""The anomaly adapter: conformal outlier detection with source inliers and a held-out target as outliers."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench.adapters import ADAPTERS, anomaly
from pyhealth.benchmarks.cpbench.shared.outlier_metrics import (
    OUTLIER_METRICS,
    outlier_metrics,
)
from pyhealth.calib.outlier import ConformalOutlierDetector
from tests.core.test_cpbench_recalibration import evaluation as source_evaluation

METRICS = ["false_discovery_rate", "power", "inlier_rejection_rate", "n_rejected", "outlier_auroc",
           "pvalue_uniformity", "n_calibration", "n_inliers", "n_outliers"]


def make(score="msp", procedure="bh", index=0, share=0.2, alpha=0.2):
    params = copy.deepcopy(dict(source_evaluation("source", index=index).params))
    params["method"] = {
        "class": ConformalOutlierDetector,
        "params": {"alpha": alpha, "score": score, "procedure": procedure},
        "options": {"outlier_share": share, "calibration_kwargs": {}},
    }
    params["metrics"] = list(METRICS)
    return Evaluation(params)


def run(ev):
    with tempfile.TemporaryDirectory() as directory:
        return anomaly.run(ev, Path(directory))


class TestMetrics(unittest.TestCase):
    def test_by_hand(self):
        m = outlier_metrics([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.3], [0.9, 0.5, 0.05, 0.4],
                            [False, False, True, False], OUTLIER_METRICS, 99)
        self.assertEqual((m["false_discovery_rate"], m["power"], m["inlier_rejection_rate"]), (0.0, 0.5, 0.0))
        self.assertEqual((m["n_rejected"], m["n_inliers"], m["n_outliers"], m["n_calibration"]), (1, 2, 2, 99))
        self.assertAlmostEqual(m["outlier_auroc"], 1.0)            # outlier scores 0.9, 0.3 all exceed inlier scores 0.1, 0.2

    def test_false_discoveries_are_counted_among_the_rejected(self):
        m = outlier_metrics([0, 0, 1, 1], [0.9, 0.8, 0.7, 0.1], [0.01, 0.02, 0.03, 0.9],
                            [True, True, True, False], ["false_discovery_rate", "inlier_rejection_rate"], 9)
        self.assertAlmostEqual(m["false_discovery_rate"], 2 / 3)
        self.assertEqual(m["inlier_rejection_rate"], 1.0)

    def test_no_rejections_means_no_false_discoveries(self):
        m = outlier_metrics([0, 1], [0.1, 0.2], [0.9, 0.8], [False, False], ["false_discovery_rate", "power"], 9)
        self.assertEqual((m["false_discovery_rate"], m["power"]), (0.0, 0.0))

    def test_uniform_inlier_pvalues_have_small_distance(self):
        n = 200
        p = np.arange(1, n + 2) / (n + 1.0)
        m = outlier_metrics(np.zeros(n + 1), np.zeros(n + 1), p, np.zeros(n + 1, dtype=bool), ["pvalue_uniformity"], n)
        self.assertLess(m["pvalue_uniformity"], 1e-9)

    def test_undefined_metrics_are_nan_and_unknown_ones_refused(self):
        m = outlier_metrics([0, 0], [0.1, 0.2], [0.9, 0.8], [False, False], ["power", "outlier_auroc"], 9)
        self.assertTrue(np.isnan(m["power"]) and np.isnan(m["outlier_auroc"]))
        with self.assertRaisesRegex(ValueError, "unknown outlier metrics"):
            outlier_metrics([0], [0.1], [0.9], [False], ["recall"], 9)


class TestAdapter(unittest.TestCase):
    def test_registered(self):
        self.assertIs(ADAPTERS[ConformalOutlierDetector], anomaly)

    def test_declares_the_outputs_each_score_needs(self):
        self.assertEqual(anomaly.required_model_outputs(make("msp")), {"calibration": ("y_prob", "batch:patient_id"), "test": ("y_prob",)})
        knn = anomaly.required_model_outputs(make("knn"))
        self.assertEqual((knn["test"], knn["train"]), (("embed",), ("embed",)))
        self.assertEqual(anomaly.required_model_outputs(make("mahalanobis"))["train"], ("embed",))

    def test_runs_with_every_score_and_procedure(self):
        for score in ("msp", "entropy", "knn", "mahalanobis"):
            for procedure in ("bh", "bonferroni", "pointwise"):
                result = run(make(score, procedure))
                self.assertEqual(result.status, "success", (score, procedure, result.metadata))
                m = result.metrics
                for rate in ("false_discovery_rate", "power", "inlier_rejection_rate"):
                    self.assertTrue(0.0 <= m[rate] <= 1.0, (score, procedure, rate, m[rate]))
                self.assertEqual(result.metadata["score"], score)

    def test_the_outlier_share_is_respected(self):
        for share in (0.1, 0.3, 0.5):
            m = run(make(share=share)).metrics
            got = m["n_outliers"] / (m["n_outliers"] + m["n_inliers"])
            self.assertAlmostEqual(got, share, delta=0.08)

    def test_deterministic_and_the_redraw_changes_the_draw(self):
        a, b = run(make(index=0)), run(make(index=0))
        self.assertEqual(a.metrics, b.metrics)
        c = run(make(index=1))
        self.assertNotEqual(a.metrics, c.metrics)

    def test_needs_source_calibration_redraws(self):
        params = copy.deepcopy(dict(make().params))
        params["protocol"]["redraw"].pop("calibrate_on")
        with self.assertRaisesRegex(ValueError, "calibrate_on"):
            anomaly.run(Evaluation(params), None)

    def test_rejects_unknown_options_share_and_metrics(self):
        params = copy.deepcopy(dict(make().params))
        params["method"]["options"] = {"per_class_alpha": True}
        with self.assertRaisesRegex(TypeError, "unsupported method options"):
            anomaly.run(Evaluation(params), None)
        params["method"]["options"] = {"calibration_kwargs": {"x": 1}}
        with self.assertRaisesRegex(TypeError, "no calibration_kwargs"):
            anomaly.run(Evaluation(params), None)
        params["method"]["options"] = {"outlier_share": 1.0}
        with self.assertRaisesRegex(ValueError, "outlier_share"):
            anomaly.run(Evaluation(params), None)
        params["method"]["options"] = {}
        params["metrics"] = ["accuracy"]
        with self.assertRaisesRegex(ValueError, "unknown outlier metrics"):
            anomaly.run(Evaluation(params), None)


if __name__ == "__main__":
    unittest.main()
