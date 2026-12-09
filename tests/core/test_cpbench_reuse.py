"""Shared work is computed once and its time counted in every run that uses it."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import covariate_label, generation
from pyhealth.benchmarks.cpbench.shared import subgroups
from pyhealth.datasets.sample_dataset import InMemorySampleDataset
from pyhealth.benchmarks.cpbench.protocol.timing import method_timing
from pyhealth.benchmarks.cpbench.shared.reuse import account, charge, once
from pyhealth.calib.predictioninterval import NormalizedResidualRegressor
from pyhealth.calib.predictionset import CovariateLabel
from tests.core.test_cpbench_regression import evaluation as regression
from tests.core.test_cpbench_subgroups import evaluation as classification


def run_timed(method, item, cache):
    with method_timing(method) as seconds:
        result = CPBench().evaluate([item], cache_dir=cache)[item]
    assert result.status == "success", result.metadata
    return result, seconds


class TestAccounting(unittest.TestCase):
    def test_charges_go_to_the_innermost_account(self):
        charge(1.0)  # nothing is listening
        outer, inner = {"calibration_seconds": 0.0}, {"calibration_seconds": 0.0}
        with account(outer):
            with account(inner):
                charge(2.0)
            charge(3.0)
        self.assertEqual((outer["calibration_seconds"], inner["calibration_seconds"]), (3.0, 2.0))

    def test_once_without_a_path_always_computes(self):
        calls = []
        for _ in range(2):
            value, spent, reused = once(None, lambda: calls.append(1) or len(calls))
        self.assertEqual((value, reused, len(calls)), (2, False, 2))
        self.assertGreaterEqual(spent, 0)


def kmm(alpha, draw_ratios=(0.3, 0.3, 0.4), seed=3):
    item = classification(CovariateLabel, subgroups=(), params={"alpha": alpha},
                          options={"weights": "kmm"}, metrics=("set_size",))
    params = dict(item.params)
    params["protocol"] = {**params["protocol"], "seed": seed,
                          "split": {**params["protocol"]["split"], "params": {"ratios": list(draw_ratios), "seed": seed}}}
    return Evaluation(params)


class TestKernelMeanMatching(unittest.TestCase):
    def test_weights_are_computed_once_across_levels_and_charged_each_time(self):
        calls = []
        original = covariate_label.kmm_weights

        def slow(cal, test, **kwargs):
            calls.append(len(cal))
            time.sleep(0.5)
            return original(cal, test, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(covariate_label, "kmm_weights", slow):
            first, seconds_first = run_timed(CovariateLabel, kmm(0.2), Path(folder))
            second, seconds_second = run_timed(CovariateLabel, kmm(0.4), Path(folder))
            self.assertEqual(len(calls), 1)
            for seconds in (seconds_first, seconds_second):
                self.assertGreaterEqual(seconds["calibration_seconds"], 0.5)
                self.assertLess(seconds["calibration_seconds"], 1.0)
            run_timed(CovariateLabel, kmm(0.2, seed=4), Path(folder))  # other data
            self.assertEqual(len(calls), 2)
            uncached, seconds = run_timed(CovariateLabel, kmm(0.4), None)
            self.assertGreaterEqual(seconds["calibration_seconds"], 0.5)
        self.assertEqual(uncached.metrics, second.metrics)

    def test_a_gpu_run_solves_there_and_falls_back_when_its_memory_is_full(self):
        rng = np.random.default_rng(0)
        calibration, test = rng.normal(size=(40, 2)), rng.normal(0.5, 1, (30, 2))
        original = covariate_label.kmm_weights
        expected = original(calibration, test)
        card = SimpleNamespace(uuid="test-card")

        for full in (False, True):
            devices = []

            def solve(cal, held, device=None, **settings):
                devices.append(device)
                if device is not None and full:
                    raise torch.cuda.OutOfMemoryError("no room")
                return original(cal, held, **settings)

            with self.subTest(full=full), tempfile.TemporaryDirectory() as folder, \
                    patch.object(covariate_label, "kmm_weights", solve), \
                    patch.object(torch.cuda, "get_device_properties", lambda device: card):
                got = covariate_label._matched_weights(calibration, test, {}, Path(folder), "cuda")
                np.testing.assert_array_equal(got, expected)
                self.assertEqual(devices, ["cuda", None] if full else ["cuda"])
                covariate_label._matched_weights(calibration, test, {}, Path(folder), "cuda")
                self.assertEqual(len(devices), 2 if full else 1)  # saved, not solved again
                covariate_label._matched_weights(calibration, test, {}, None, "cpu")
                self.assertIsNone(devices[-1])

    def test_weight_settings_are_part_of_the_key(self):
        calls = []
        original = covariate_label.kmm_weights

        def count(cal, test, **kwargs):
            calls.append(kwargs)
            return original(cal, test, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(covariate_label, "kmm_weights", count):
            for settings in ({}, {"B": 5.0}):
                item = kmm(0.2)
                params = dict(item.params)
                params["method"] = {**params["method"], "options": {"weights": "kmm", "weight_params": settings}}
                run_timed(CovariateLabel, Evaluation(params), Path(folder))
        self.assertEqual(calls, [{}, {"B": 5.0}])


class TestGeneration(unittest.TestCase):
    def items(self):
        from tests.core.test_cpbench_generation import evaluation as generation_run

        out = []
        for alpha, redraw in ((0.4, 0), (0.6, 0), (0.4, 1)):
            item = generation_run(alpha=alpha, redraw=redraw, epochs=2, options={
                "sampling": {"num_samples": 6, "max_new_tokens": 6}, "judge": {"threshold": 0.5}})
            params = dict(item.params)
            params["protocol"] = {**params["protocol"], "subgroups": ["group"]}
            out.append(Evaluation(params))
        return out

    def test_later_runs_neither_judge_nor_reread_and_agree_with_fresh_ones(self):
        judged, reads = [], []
        original, getitem = generation.make_record, InMemorySampleDataset.__getitem__

        def count(*args, **kwargs):
            judged.append(1)
            return original(*args, **kwargs)

        def read(dataset, index):
            reads.append(1)
            return getitem(dataset, index)

        loader = generation.get_dataloader

        def load(*args, **kwargs):
            reads.append("loader")
            return loader(*args, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(generation, "make_record", count), \
                patch.object(InMemorySampleDataset, "__getitem__", read), \
                patch.object(generation, "get_dataloader", load):
            first, second, third = self.items()
            a = CPBench().evaluate([first], cache_dir=Path(folder))[first]
            self.assertEqual(a.status, "success", a.metadata)
            self.assertEqual(len(judged), 64)  # the held-out pool of re-draw 0
            reads.clear()
            b = CPBench().evaluate([second], cache_dir=Path(folder))[second]
            self.assertEqual((len(judged), len(reads)), (64, 0))
            c = CPBench().evaluate([third], cache_dir=Path(folder))[third]
            self.assertEqual(len(judged), 64)  # another split of the same pool
        for item, cached in zip(self.items(), (a, b, c)):
            with tempfile.TemporaryDirectory() as folder:
                generation._JUDGED.clear()
                subgroups._FIELDS.clear()
                alone = CPBench().evaluate([item], cache_dir=Path(folder))[item]
            self.assertEqual(sorted(alone.metrics), sorted(cached.metrics))
            for name, value in alone.metrics.items():
                np.testing.assert_allclose(cached.metrics[name], value, err_msg=name, equal_nan=True)

    def test_records_of_other_samples_are_not_reused(self):
        sample = {"candidates": [["a"], ["b"]], "log_probs": [-1.0, -2.0], "lengths": [2, 2], "reference": ["a"]}
        other = {**sample, "log_probs": [-3.0, -4.0], "reference": ["b"]}
        judge = {"threshold": 0.5, "code_chars": 3}
        first = generation._judged([sample], ["p"], judge, "file")[0]
        second = generation._judged([other], ["p"], judge, "file")[0]
        self.assertEqual((first.admissible.tolist(), second.admissible.tolist()), ([True, False], [False, True]))
        again = generation._judged([other], ["p"], judge, "file")[0]
        self.assertIs(again, second)
        stricter = generation._judged([other], ["p"], {"threshold": 1.0, "code_chars": 0}, "file")[0]
        self.assertIsNot(stricter, second)


class TestSharedHelper(unittest.TestCase):
    def test_a_reused_fit_is_charged(self):
        original = NormalizedResidualRegressor._fit

        def slow(self, *args):
            time.sleep(0.5)
            return original(self, *args)

        with tempfile.TemporaryDirectory() as folder, patch.object(NormalizedResidualRegressor, "_fit", slow):
            for alpha in (0.2, 0.3):
                _, seconds = run_timed(
                    NormalizedResidualRegressor, regression(NormalizedResidualRegressor, alpha=alpha), Path(folder)
                )
                self.assertGreaterEqual(seconds["calibration_seconds"], 0.5, alpha)
                self.assertLess(seconds["calibration_seconds"], 1.0, alpha)


if __name__ == "__main__":
    unittest.main()
