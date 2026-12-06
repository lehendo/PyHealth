"""calibrate_on: source calibration against target recalibration on one test set."""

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
from pyhealth.benchmarks.cpbench.shared.redraws import budget_rows
from tests.core.test_cpbench_redraws import BLOCKS, document, make_evaluation, patients

RATIOS = (0.4, 0.3, 0.3)  # training, source calibration, pool


def evaluation(calibrate_on, index=0, budget=None, ratios=RATIOS):
    params = copy.deepcopy(dict(make_evaluation(index, ratios=ratios).params))
    params["protocol"]["redraw"]["calibrate_on"] = calibrate_on
    if budget is not None:
        params["protocol"]["redraw"]["calibration_patients"] = budget
    return Evaluation(params)


def splits_of(ev):
    return preparation.load_splits(
        ev.params["dataset"], ev.params["task"], ev.params["protocol"]["split"],
        redraw=ev.params["protocol"]["redraw"], seed=7,
    )


def cached(ev, directory):
    _, _, model = preparation.prepare_evaluation(
        ev,
        required=("calibration", "test"),
        outputs={"calibration": ("y_prob",), "test": ("y_prob",)},
        cache_dir=Path(directory),
    )
    return {r: set(model.predictions[r]["batch:patient_id"].tolist()) for r in ("calibration", "test")}


class TestBudgetRows(unittest.TestCase):
    IDS = [f"p{i // 2}" for i in range(40)]

    def test_all_rows_without_a_budget(self):
        self.assertTrue(budget_rows(self.IDS, seed=0, index=0).all())

    def test_budgets_are_nested_and_vary_with_seed_and_index(self):
        pick = lambda n, seed=0, index=0: budget_rows(self.IDS, seed=seed, index=index, calibration_patients=n)
        self.assertEqual(int(pick(5).sum()), 10)
        self.assertTrue(np.all(pick(5) <= pick(12)))
        self.assertFalse(np.array_equal(pick(5), pick(5, index=1)))
        self.assertFalse(np.array_equal(pick(5), pick(5, seed=1)))

    def test_a_budget_larger_than_the_part_is_refused(self):
        with self.assertRaisesRegex(ValueError, "exceeds the 20"):
            budget_rows(self.IDS, seed=0, index=0, calibration_patients=21)


class TestSplits(unittest.TestCase):
    def test_source_and_pool_calibration_share_the_test_patients(self):
        source, pool = splits_of(evaluation("source")), splits_of(evaluation("pool"))
        self.assertEqual(patients(source["test"]), patients(pool["test"]))
        self.assertEqual(patients(source["train"]), patients(pool["train"]))
        self.assertEqual(patients(source["calibration"]), patients(source["source"]))
        self.assertTrue(patients(pool["calibration"]) <= patients(pool["pool"]))
        self.assertFalse(patients(pool["calibration"]) & patients(pool["test"]))
        self.assertFalse(patients(source["calibration"]) & patients(source["pool"]))

    def test_budget_applies_to_either_origin(self):
        for origin in ("source", "pool"):
            self.assertEqual(len(patients(splits_of(evaluation(origin, budget=6))["calibration"])), 6, origin)

    def test_cached_runs_use_the_same_patients_as_the_dataset_split(self):
        with tempfile.TemporaryDirectory() as directory:
            for origin in ("pool", "source"):  # pool first: source outputs are added to the cache later
                for budget in (None, 6):
                    ev = evaluation(origin, budget=budget)
                    expected = splits_of(ev)
                    got = cached(ev, directory)
                    self.assertEqual(got["calibration"], patients(expected["calibration"]), (origin, budget))
                    self.assertEqual(got["test"], patients(expected["test"]), (origin, budget))
            checkpoints = [p for p in (Path(directory) / "cpbench" / "checkpoints").iterdir() if p.is_dir()]
        self.assertEqual(len(checkpoints), 1)

    def test_a_two_part_split_is_refused(self):
        with self.assertRaisesRegex(ValueError, "train, source, pool"):
            splits_of(evaluation("source", ratios=(0.4, 0.6)))

    def test_four_parts_keep_a_validation_part(self):
        splits = splits_of(evaluation("pool", ratios=(0.3, 0.1, 0.3, 0.3)))
        self.assertEqual(set(splits), {"train", "validation", "source", "pool", "calibration", "test"})

    def test_both_origins_run_and_record_their_sizes(self):
        sizes = {}
        for origin in ("source", "pool"):
            ev = evaluation(origin)
            result = CPBench().evaluate([ev])[ev]
            self.assertEqual(result.status, "success", result.metadata)
            sizes[origin] = (result.metadata["n_calibration"], result.metadata["n_test"])
        self.assertEqual(sizes["source"][1], sizes["pool"][1])
        self.assertEqual(sizes["source"][0], 45)  # all of the 30% source part of 150 patients
        self.assertEqual(sizes["pool"][0], 22)  # half of the 30% pool

    def test_unknown_origin_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "calibrate_on"):
            CPBench().evaluate([evaluation("target")])


class TestSuites(unittest.TestCase):
    def suite(self, calibrate_on, ratios=RATIOS, **extra):
        redraws = {"count": 2, "calibrate_on": calibrate_on, **extra}
        return parse_suite(document(redraws=redraws, split={"ratios": list(ratios)}))

    def test_each_origin_is_a_paired_cell(self):
        runs = expand(self.suite(["source", "pool"], calibration_patients=[5]), dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2 * 2 * 2)
        self.assertEqual({r.cell["calibrate_on"] for r in runs}, {"source", "pool"})
        for run in runs:
            self.assertEqual(run.evaluation.params["protocol"]["redraw"]["calibrate_on"], run.cell["calibrate_on"])
        states = lambda o: [r.evaluation.params["method"]["params"]["random_state"] for r in runs if r.cell["calibrate_on"] == o]
        self.assertEqual(states("source"), states("pool"))

    def test_invalid_origins(self):
        for bad in ([], ["target"], ["pool", "pool"], "pool"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.suite(bad)

    def test_two_ratios_are_refused_with_calibrate_on(self):
        with self.assertRaisesRegex(ValueError, "3 or 4"):
            self.suite(["pool"], ratios=(0.4, 0.6))

    def test_canary_keeps_one_origin(self):
        self.assertEqual(canary_suite(self.suite(["source", "pool"])).redraws.calibrate_on, ("source",))


if __name__ == "__main__":
    unittest.main()
