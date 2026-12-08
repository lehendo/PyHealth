"""Shared work is computed once and its time counted in every run that uses it."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import covariate_label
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
