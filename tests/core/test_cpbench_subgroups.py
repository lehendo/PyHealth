"""Subgroup results: reported the same way for every method."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol.grid import expand
from pyhealth.benchmarks.cpbench.protocol.spec import parse_suite
from pyhealth.benchmarks.cpbench.shared.subgroups import (
    MIN_GROUP_SIZE,
    _per_row,
    _same_rows,
    group_report,
    run_with_subgroups,
)
from pyhealth.calib.predictioninterval import SplitConformalRegressor
from pyhealth.calib.predictionset import (
    LABEL,
    AdaptiveConformalInference,
    BaseConformal,
    ConformalRiskControl,
    GroupConditionalConformal,
)
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP


class TestGroupReport(unittest.TestCase):
    def test_hand_computed(self):
        report = group_report(
            [1, 0, 1, 0, 0, 0, 1, 1], [1, 2, 3, 3, 3, 3, 1, 1], list("aabbbbcc"), min_group_size=2
        )
        self.assertEqual(
            {g: report[f"{g}/miscoverage"] for g in "abc"}, {"a": 0.5, "b": 0.25, "c": 1.0}
        )
        self.assertEqual({g: report[f"{g}/set_size"] for g in "abc"}, {"a": 1.5, "b": 3.0, "c": 1.0})
        self.assertEqual([report[f"{g}/n"] for g in "abc"], [2.0, 4.0, 2.0])
        self.assertEqual(report["worst_miscoverage"], 1.0)
        self.assertEqual(report["miscoverage_gap"], 0.75)

    def test_small_groups_are_listed_but_do_not_decide(self):
        self.assertEqual(MIN_GROUP_SIZE, 30)
        errors = [0] * 30 + [1] * 29 + [1] * 3 + [0] * 28
        groups = ["a"] * 30 + ["tiny"] * 29 + ["b"] * 31
        report = group_report(errors, np.ones(90), groups)
        self.assertEqual(report["tiny/miscoverage"], 1.0)
        self.assertAlmostEqual(report["worst_miscoverage"], 3 / 31)
        self.assertAlmostEqual(report["miscoverage_gap"], 3 / 31)

    def test_no_large_group_is_nan(self):
        report = group_report([1, 0], [1, 1], ["a", "b"])
        self.assertTrue(math.isnan(report["worst_miscoverage"]))
        self.assertTrue(math.isnan(report["miscoverage_gap"]))

    def test_bad_inputs(self):
        for args in (([1], [1, 1], ["a"]), ([1, 0], [1, 0], ["a"]), ([], [], []), ([[1]], [[1]], [["a"]])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                group_report(*args)

    def test_rows_of_each_prediction_kind(self):
        errors, sizes, names = _per_row(
            {"y_true": np.array([1, 0]), "y_predset": np.array([[1, 0], [1, 1]])}
        )
        self.assertEqual((errors.tolist(), sizes.tolist(), names), ([1.0, 0.0], [1, 2], {}))
        errors, sizes, names = _per_row({
            "y_true": np.array([[1, 1, 0], [0, 0, 0]]), "y_predset": np.array([[1, 0, 1], [1, 0, 0]]),
        })
        self.assertEqual((errors.tolist(), sizes.tolist()), ([0.5, 0.0], [2, 1]))
        self.assertEqual(names, {"error_name": "false_negative_rate"})
        errors, sizes, names = _per_row({
            "y_true": np.array([1.0, 2.0, 5.0, 0.0]),
            "y_interval": np.array([[1.0, 2.0], [0.0, 2.0], [0.0, 4.0], [1.0, 0.5]]),
        })
        self.assertEqual(errors.tolist(), [False, False, True, True])
        self.assertEqual(sizes.tolist(), [1.0, 2.0, 4.0, 0.0])
        self.assertEqual(names, {"size_name": "interval_width"})
        with self.assertRaisesRegex(ValueError, "apply to"):
            _per_row({"y_true": np.array([1])})

    def test_rows_must_match(self):
        class Model:
            mode = "multiclass"

        truth = np.array([0, 1, 2])
        self.assertTrue(_same_rows(truth, truth.reshape(-1, 1), Model()))
        self.assertFalse(_same_rows(truth, truth[::-1], Model()))
        self.assertFalse(_same_rows(truth, truth[:2], Model()))

        class Processor:
            center, scale = 10.0, 2.0

        class Scaled:
            mode, label_keys = "regression", ["y"]

            class dataset:
                output_processors = {"y": Processor()}

        self.assertTrue(_same_rows(np.array([10.0, 14.0]), np.array([[0.0], [2.0]]), Scaled()))
        self.assertFalse(_same_rows(np.array([0.0, 2.0]), np.array([[0.0], [2.0]]), Scaled()))


def evaluation(method=BaseConformal, *, subgroups=("group",), mode="multiclass", params=None,
               metrics=("set_size",), options=None, feedback="none"):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": [0.3, 0.3, 0.4], "seed": 3}},
        "seed": 3, "batch_size": 32, "device": "cpu", "order": "dataset", "feedback": feedback,
    }
    if subgroups:
        protocol["subgroups"] = list(subgroups)
    return Evaluation({
        "dataset": {"class": SyntheticDataset, "params": {
            "seed": 5, "mode": mode, "groups": 3, "n_train": 150, "n_calibration": 150, "n_test": 150,
        }},
        "task": {"class": SyntheticTask, "params": {"mode": mode}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8},
                  "training": {"epochs": 2}},
        "method": {"class": method, "params": params or {"alpha": 0.2}, "options": options or {}},
        "metrics": list(metrics),
        "protocol": protocol,
    })


class TestEveryMethod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_one(self, item, cache=True):
        return CPBench().evaluate([item], cache_dir=self.cache if cache else None)[item]

    def check(self, result, error_name, size_name, n):
        self.assertEqual(result.status, "success", result.metadata)
        names = ["g0", "g1", "g2"]
        counts = [result.metrics[f"subgroup/group/{g}/n"] for g in names]
        self.assertEqual(sum(counts), n)
        overall = sum(
            result.metrics[f"subgroup/group/{g}/{error_name}"] * c for g, c in zip(names, counts)
        ) / n
        for g in names:
            self.assertIn(f"subgroup/group/{g}/{size_name}", result.metrics)
        errors = [result.metrics[f"subgroup/group/{g}/{error_name}"] for g in names]
        self.assertEqual(result.metrics[f"subgroup/group/worst_{error_name}"], max(errors))
        return overall

    def groups_by_hand(self, item, result):
        """Group each saved row through its patient, independently of the harness."""
        from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
            prepare_evaluation,
        )

        params = dict(item.params)
        params["protocol"] = {k: v for k, v in params["protocol"].items() if k != "subgroups"}
        _, splits, _ = prepare_evaluation(Evaluation(params), required=("test",), cache_dir=self.cache)
        return np.array([sample["group"] for sample in splits["test"]])

    def test_classification_methods_report_the_same_names(self):
        keys = []
        for method, feedback in ((BaseConformal, "none"), (LABEL, "none"),
                                 (GroupConditionalConformal, "none"),
                                 (AdaptiveConformalInference, "immediate")):
            options = None
            params = {"alpha": 0.2, "group_key": "group"} if method is GroupConditionalConformal else None
            item = evaluation(method, params=params, options=options, feedback=feedback,
                              metrics=("miscoverage_overall_ps", "set_size"))
            result = self.run_one(item)
            overall = self.check(result, "miscoverage", "set_size", result.metadata.get("n_test", 180))
            self.assertAlmostEqual(overall, result.metrics["miscoverage_overall_ps"])
            keys.append(sorted(k for k in result.metrics if k.startswith("subgroup/")))
            with np.load(result.artifact) as saved:
                covered = saved["y_predset"][np.arange(len(saved["y_true"])), saved["y_true"]]
            groups = self.groups_by_hand(item, result)
            for g in ("g0", "g1", "g2"):
                self.assertAlmostEqual(
                    result.metrics[f"subgroup/group/{g}/miscoverage"], 1 - covered[groups == g].mean()
                )
        self.assertTrue(all(k == keys[0] for k in keys))

    def test_an_ordered_stream_keeps_rows_with_their_groups(self):
        item = evaluation(AdaptiveConformalInference, feedback="immediate",
                          options={"order_by": "group"}, metrics=("miscoverage_overall_ps",))
        result = self.run_one(item)
        self.assertEqual(result.status, "success", result.metadata)
        with np.load(result.artifact) as saved:
            order = saved["stream_position_row"]
            covered = saved["y_predset"][np.arange(len(saved["y_true"])), saved["y_true"]]
        groups = self.groups_by_hand(item, result)[order]
        self.assertEqual(groups.tolist(), sorted(groups.tolist()))
        for g in ("g0", "g1", "g2"):
            self.assertAlmostEqual(
                result.metrics[f"subgroup/group/{g}/miscoverage"], 1 - covered[groups == g].mean()
            )

    def test_multilabel_and_regression(self):
        result = self.run_one(evaluation(ConformalRiskControl, mode="multilabel",
                                         metrics=("false_negative_rate",)))
        overall = self.check(result, "false_negative_rate", "set_size", 180)
        self.assertAlmostEqual(overall, result.metrics["false_negative_rate"])
        result = self.run_one(evaluation(SplitConformalRegressor, mode="regression",
                                         metrics=("miscoverage_overall_ps", "interval_width")))
        overall = self.check(result, "miscoverage", "interval_width", 180)
        self.assertAlmostEqual(overall, result.metrics["miscoverage_overall_ps"])

    def test_several_fields(self):
        result = self.run_one(evaluation(subgroups=("group", "record_id")))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertIn("subgroup/group/g1/n", result.metrics)
        ones = [k for k in result.metrics if k.startswith("subgroup/record_id/") and k.endswith("/n")]
        self.assertEqual(len(ones), 180)
        self.assertTrue(math.isnan(result.metrics["subgroup/record_id/worst_miscoverage"]))

    def test_predictions_for_other_rows_are_refused(self):
        item = evaluation(subgroups=())
        good = self.run_one(item)
        with np.load(good.artifact) as saved:
            arrays = {name: saved[name] for name in saved.files}
        arrays["y_true"] = np.roll(arrays["y_true"], 1)
        wrong = self.cache / "wrong.npz"
        np.savez(wrong, **arrays)
        with self.assertRaisesRegex(ValueError, "different samples"):
            run_with_subgroups(
                evaluation(), self.cache, lambda *_: Result("success", {}, {}, artifact=wrong)
            )

    def test_generation_groups_its_patients(self):
        from tests.core.test_cpbench_generation import evaluation as generation

        for redraw in (None, 0):
            item = generation(alpha=0.6, redraw=redraw, epochs=2, options={
                "sampling": {"num_samples": 6, "max_new_tokens": 6}, "judge": {"threshold": 0.5}})
            params = dict(item.params)
            params["protocol"] = {**params["protocol"], "subgroups": ["group"]}
            result = self.run_one(Evaluation(params))
            self.assertEqual(result.status, "success", result.metadata)
            with np.load(result.artifact) as saved:
                missed, sizes = saved["missed"], saved["set_size"]
            groups = self.groups_by_hand(item, result)
            self.assertEqual(len(groups), len(missed))
            for g in ("g0", "g1", "g2"):
                self.assertAlmostEqual(
                    result.metrics[f"subgroup/group/{g}/miscoverage"], missed[groups == g].mean()
                )
                self.assertAlmostEqual(
                    result.metrics[f"subgroup/group/{g}/set_size"], sizes[groups == g].mean()
                )

    def test_without_subgroups_nothing_is_added(self):
        result = self.run_one(evaluation(subgroups=()))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(list(result.metrics), ["set_size"])

    def test_it_needs_a_cache_and_the_field(self):
        result = self.run_one(evaluation(), cache=False)
        self.assertEqual(result.status, "failed")
        self.assertIn("cache_dir", result.metadata["error"])
        result = self.run_one(evaluation(subgroups=("nowhere",)))
        self.assertEqual(result.status, "failed")
        self.assertIn("nowhere", result.metadata["error"])

    def test_bad_protocol_values(self):
        for value in ("group", [], ["a", "a"], [1], [""]):
            item = evaluation()
            params = dict(item.params)
            params["protocol"] = {**params["protocol"], "subgroups": value}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "protocol.subgroups"):
                self.run_one(Evaluation(params))


class TestSuite(unittest.TestCase):
    def document(self, **dataset):
        return {
            "name": "s", "seeds": [1], "alphas": [0.1], "metrics": ["set_size"],
            "methods": [{"name": "label", "class": "pyhealth.calib.predictionset.LABEL"}],
            "datasets": [{
                "name": "d", "task": {"class": "examples.cpbench.synthetic_data.SyntheticTask"},
                "models": [{"name": "mlp", "class": "pyhealth.models.MLP"}], **dataset,
            }],
        }

    def protocol(self, **dataset):
        runs = expand(
            parse_suite(self.document(**dataset)),
            dataset_blocks={"d": {"class": SyntheticDataset, "params": {}}},
        )
        return dict(runs[0].evaluation.params["protocol"])

    def test_a_dataset_entry_lists_its_subgroups(self):
        self.assertEqual(list(self.protocol(subgroups=["sex", "age"])["subgroups"]), ["sex", "age"])
        self.assertNotIn("subgroups", self.protocol())

    def test_bad_lists(self):
        for value in ("sex", ["sex", "sex"], [3], [""]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "subgroups"):
                parse_suite(self.document(subgroups=value))


if __name__ == "__main__":
    unittest.main()
