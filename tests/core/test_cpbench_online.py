"""Online methods through CPBench: feedback after each prediction."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.predictionset import AdaptiveConformalInference
from pyhealth.datasets import PatientSplit, get_dataloader
from pyhealth.models import MLP
from tests.core.test_cpbench_redraws import BLOCKS, document
from tests.core.test_cpbench_regression import Dataset as RegressionDataset, Task as RegressionTask

METRICS = ["miscoverage_overall_ps", "set_size"]


def evaluation(mode="multiclass", *, feedback="immediate", gamma=0.05, options=None):
    if mode == "regression":
        dataset, task = {"class": RegressionDataset, "params": {}}, {"class": RegressionTask, "params": {}}
        metrics = ["miscoverage_overall_ps", "interval_width", "mae"]
    else:
        dataset = {"class": SyntheticDataset, "params": {"seed": 5, "mode": mode}}
        task = {"class": SyntheticTask, "params": {"mode": mode}}
        metrics = list(METRICS)
    return Evaluation({
        "dataset": dataset, "task": task,
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 3}},
        "method": {"class": AdaptiveConformalInference, "params": {"alpha": 0.2, "gamma": gamma},
                   "options": {"calibration_kwargs": {}} if options is None else options},
        "metrics": metrics,
        "protocol": {
            "split": {"class": PatientSplit, "params": {"ratios": [0.4, 0.4, 0.2], "seed": 2}},
            "seed": 2, "batch_size": 7, "device": "cpu", "order": "dataset", "feedback": feedback,
        },
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestOnlineAdapter(unittest.TestCase):
    def test_equals_the_method_run_over_the_test_stream(self):
        item = evaluation()
        result = run(item)
        self.assertEqual(result.status, "success", result.metadata)
        with _seeded(2):
            _, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            method = AdaptiveConformalInference(model, alpha=0.2, gamma=0.05)
            method.calibrate(splits["calibration"])
            batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
            out = method(x=batch["x"], label=batch["label"])
        sets = out["y_predset"].numpy()
        truth = batch["label"].numpy()
        self.assertAlmostEqual(result.metrics["set_size"], sets.sum(1).mean())
        self.assertAlmostEqual(result.metrics["miscoverage_overall_ps"], 1 - sets[np.arange(len(truth)), truth].mean())
        self.assertAlmostEqual(result.metadata["final_alpha"], method.alpha_t)
        self.assertNotEqual(result.metadata["final_alpha"], 0.2)  # feedback reached the method
        self.assertNotIn("n_calibration", result.metadata)  # no split conformal reference online

    def test_every_mode_runs_cached_and_not(self):
        for mode in ("multiclass", "binary", "regression"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                direct, cached = run(evaluation(mode)), run(evaluation(mode), Path(directory))
                self.assertEqual(direct.status, "success", direct.metadata)
                self.assertEqual(cached.status, "success", cached.metadata)
                self.assertTrue(Path(cached.artifact).exists())
                for name in direct.metrics:
                    self.assertAlmostEqual(float(cached.metrics[name]), float(direct.metrics[name]), delta=1e-3, msg=name)
                if mode == "regression":
                    self.assertGreater(direct.metrics["interval_width"], 15)  # original units
                else:
                    self.assertLessEqual(direct.metrics["set_size"], 3 if mode == "multiclass" else 2)

    def test_feedback_must_be_immediate(self):
        result = run(evaluation(feedback="none"))
        self.assertEqual(result.status, "failed")
        self.assertIn("feedback", str(result.metadata))

    def test_unknown_options_fail(self):
        result = run(evaluation(options={"calibration_kwargs": {}, "extra": 1}))
        self.assertEqual(result.status, "failed")
        self.assertIn("unsupported method options", str(result.metadata))


class TestGrid(unittest.TestCase):
    def test_suites_give_online_methods_feedback(self):
        spec = parse_suite(document(
            redraws=None, split={"ratios": [0.4, 0.4, 0.2]},
            methods=[
                {"name": "aci", "class": "pyhealth.calib.predictionset.AdaptiveConformalInference"},
                {"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"},
            ],
        ))
        feedback = {r.cell["method"]: r.evaluation.params["protocol"]["feedback"] for r in expand(spec, dataset_blocks=BLOCKS)}
        self.assertEqual(feedback, {"aci": "immediate", "naive": "none"})


if __name__ == "__main__":
    unittest.main()
