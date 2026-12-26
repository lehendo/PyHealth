"""Online methods through CPBench: feedback after each prediction."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters.online import _stream_order
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.calib.predictionset import AdaptiveConformalInference
from pyhealth.datasets import PatientSplit, get_dataloader
from pyhealth.models import MLP
from tests.core.test_cpbench_redraws import BLOCKS, document
from tests.core.test_cpbench_regression import Dataset as RegressionDataset
from tests.core.test_cpbench_regression import Task as RegressionTask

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


class TestStreamOrder(unittest.TestCase):
    def evaluation(self, order_by):
        params = copy.deepcopy(dict(evaluation().params))
        params["dataset"]["params"]["groups"] = 3
        params["method"]["options"] = {"calibration_kwargs": {}, "order_by": order_by}
        return Evaluation(params)

    def direct(self, item, key_of):
        with _seeded(2):
            _, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            method = AdaptiveConformalInference(model, alpha=0.2, gamma=0.05)
            method.calibrate(splits["calibration"])
            samples = [splits["test"][i] for i in range(len(splits["test"]))]
            order = sorted(range(len(samples)), key=lambda i: (key_of(samples[i]), i))
            x = torch.stack([samples[i]["x"] for i in order])
            y = torch.stack([samples[i]["label"] for i in order])
            sets = method(x=x, label=y)["y_predset"].numpy()
        return sets, y.numpy(), order, method.alpha_t

    def check(self, result, sets, truth, alpha_t):
        self.assertEqual(result.status, "success", result.metadata)
        self.assertAlmostEqual(result.metrics["set_size"], sets.sum(1).mean())
        self.assertAlmostEqual(result.metrics["miscoverage_overall_ps"], 1 - sets[np.arange(len(truth)), truth].mean())
        self.assertAlmostEqual(result.metadata["final_alpha"], alpha_t)

    def test_a_sample_field_orders_the_stream_cached_and_not(self):
        item = self.evaluation("group")
        sets, truth, order, alpha_t = self.direct(item, lambda s: s["group"])
        self.assertNotEqual(order, sorted(order))  # the order really differs from the dataset's
        self.check(run(item), sets, truth, alpha_t)
        with tempfile.TemporaryDirectory() as directory:
            cached = run(item, Path(directory))
            self.check(cached, sets, truth, alpha_t)
            with np.load(cached.artifact) as saved:
                np.testing.assert_array_equal(saved["stream_position_row"], order)

    def test_a_registry_axis_orders_patients_by_group(self):
        def groups(dataset, axis):
            self.assertEqual((dataset, axis), ("mimic4", "temporal"))
            return {f"test-{i}": str(2 - i % 3) for i in range(30)} | {
                f"{role}-{i}": "0" for role in ("train", "calibration") for i in range(60)
            }

        item = self.evaluation({"dataset": "mimic4", "axis": "temporal"})
        table = groups("mimic4", "temporal")
        sets, truth, order, alpha_t = self.direct(item, lambda s: table[s["patient_id"]])
        with patch("pyhealth.benchmarks.cpbench.adapters.online.patient_groups", groups), \
                tempfile.TemporaryDirectory() as directory:
            result = run(item, Path(directory))
            self.check(result, sets, truth, alpha_t)
            # metrics alone can agree between two orders, so compare the order itself
            with np.load(result.artifact) as saved:
                np.testing.assert_array_equal(saved["stream_position_row"], order)

    def test_patients_without_a_group_fail(self):
        item = self.evaluation({"dataset": "mimic4", "axis": "temporal"})
        with patch("pyhealth.benchmarks.cpbench.adapters.online.patient_groups", lambda d, a: {}):
            result = run(item)
        self.assertEqual(result.status, "failed")
        self.assertIn("have no temporal group", str(result.metadata))

    def test_malformed_order_fails(self):
        for bad in ("", 3, {"dataset": "mimic4"}, {"dataset": "m", "axis": "a", "x": 1}):
            with self.subTest(bad=bad):
                result = run(self.evaluation(bad))
                self.assertEqual(result.status, "failed")
                self.assertIn("order_by", str(result.metadata))

    def test_numbers_sort_as_numbers(self):
        for values in (["10", "9", "100", "9"], [torch.tensor(v) for v in (10, 9, 100, 9)]):
            self.assertEqual(list(_stream_order("t", values)), [1, 3, 0, 2])
        self.assertEqual(list(_stream_order("t", ["b", "a", "c"])), [1, 0, 2])
        self.assertEqual(list(_stream_order("t", ["2015-02-01", "2014-12-31"])), [1, 0])

    def test_missing_values_are_refused(self):
        for absent in (None, "", float("nan")):
            with self.subTest(absent=absent), self.assertRaisesRegex(ValueError, "1 test samples"):
                _stream_order("t", [3, absent, 1])

    def test_an_ordered_collection_keeps_the_datasets_collate_function(self):
        loader = SimpleNamespace(collate_fn=lambda items: {"v": np.array(items) * 10})
        with patch("pyhealth.benchmarks.cpbench.shared.collection.get_dataloader", lambda *a, **k: loader):
            out = collect_predictions([1, 2, 3], 2, lambda batch: {"v": batch["v"]}, order=[2, 0, 1])
        self.assertEqual(out["v"].tolist(), [30, 10, 20])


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
