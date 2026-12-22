"""Calibration budgets: nested calibration sets scored on the same test patients."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.compat import canary_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.redraws import calibration_rows
from tests.core.test_cpbench_redraws import BLOCKS, document, make_evaluation, patients

IDS = [f"p{i // 2}" for i in range(80)]  # 40 patients, 2 rows each


def rows(budget=None, index=0):
    return calibration_rows(IDS, seed=3, index=index, calibration_fraction=0.5, calibration_patients=budget)


def with_budget(budget, index=0):
    params = copy.deepcopy(dict(make_evaluation(index).params))
    params["protocol"]["redraw"]["calibration_patients"] = budget
    return Evaluation(params)


class TestBudgetRows(unittest.TestCase):
    def test_a_budget_is_a_patient_count_within_the_calibration_share(self):
        mask = rows(7)
        self.assertEqual(len({IDS[i] for i in np.flatnonzero(mask)}), 7)
        self.assertEqual(int(mask.sum()), 14)

    def test_budgets_are_nested_and_inside_the_full_calibration_part(self):
        small, large, full = rows(5), rows(15), rows()
        self.assertTrue(np.all(small <= large))
        self.assertTrue(np.all(large <= full))
        np.testing.assert_array_equal(rows(20), full)

    def test_a_budget_larger_than_the_share_is_refused(self):
        with self.assertRaisesRegex(ValueError, "exceeds the 20"):
            rows(21)


class TestBudgetEvaluations(unittest.TestCase):
    def prepared(self, budget, cache_dir):
        ev = with_budget(budget)
        _, _, model = preparation.prepare_evaluation(
            ev,
            required=("calibration", "test"),
            outputs={"calibration": ("y_prob",), "test": ("y_prob",)},
            cache_dir=cache_dir,
        )
        return {role: set(model.predictions[role]["batch:patient_id"].tolist()) for role in ("calibration", "test")}

    def test_cached_budgets_share_the_test_patients(self):
        with tempfile.TemporaryDirectory() as directory:
            small, large = self.prepared(5, Path(directory)), self.prepared(20, Path(directory))
            checkpoints = [p for p in (Path(directory) / "cpbench" / "checkpoints").iterdir() if p.is_dir()]
        self.assertEqual(small["test"], large["test"])
        self.assertEqual((len(small["calibration"]), len(large["calibration"])), (5, 20))
        self.assertTrue(small["calibration"] <= large["calibration"])
        self.assertFalse(large["calibration"] & large["test"])
        self.assertEqual(len(checkpoints), 1)

    def test_dataset_path_agrees_with_the_cached_path(self):
        ev = with_budget(5)
        splits = preparation.load_splits(
            ev.params["dataset"], ev.params["task"], ev.params["protocol"]["split"],
            redraw=ev.params["protocol"]["redraw"], seed=7,
        )
        with tempfile.TemporaryDirectory() as directory:
            cached = self.prepared(5, Path(directory))
        self.assertEqual(patients(splits["calibration"]), cached["calibration"])
        self.assertEqual(patients(splits["test"]), cached["test"])

    def test_results_record_the_budget_sized_calibration_set(self):
        ev = with_budget(10)
        result = CPBench().evaluate([ev])[ev]
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual((result.metadata["n_calibration"], result.metadata["n_test"]), (10, 45))

    def test_invalid_budgets_in_a_protocol_are_rejected(self):
        for budget in (0, -1, 1.5, True):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "calibration_patients"):
                CPBench().evaluate([with_budget(budget)])


class TestBudgetSuites(unittest.TestCase):
    def suite(self, budgets):
        return parse_suite(document(redraws={"count": 2, "calibration_fraction": 0.5, "calibration_patients": budgets}))

    def test_every_budget_is_a_cell_with_every_seed_and_redraw(self):
        runs = expand(self.suite([5, 20]), dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2 * 2 * 2)  # budgets x seeds x re-draws
        self.assertEqual(len({r.cell_key for r in runs}), 2)
        for run in runs:
            budget = run.cell["calibration_patients"]
            self.assertEqual(run.evaluation.params["protocol"]["redraw"]["calibration_patients"], budget)
        by_budget = {
            b: [r.evaluation.params["method"]["params"]["random_state"] for r in runs if r.cell["calibration_patients"] == b]
            for b in (5, 20)
        }
        self.assertEqual(by_budget[5], by_budget[20])  # budgets are paired

    def test_without_budgets_cells_are_unchanged(self):
        runs = expand(parse_suite(document()), dataset_blocks=BLOCKS)
        self.assertNotIn("calibration_patients", runs[0].cell)
        self.assertNotIn("calibration_patients", runs[0].evaluation.params["protocol"]["redraw"])

    def test_invalid_budgets_in_a_suite(self):
        for budgets in ([0], [5, 5], 5, [True], ["5"]):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                self.suite(budgets)

    def test_compatibility_canary_drops_the_sweep(self):
        self.assertEqual(canary_suite(self.suite([5, 20])).redraws.calibration_patients, ())


if __name__ == "__main__":
    unittest.main()
