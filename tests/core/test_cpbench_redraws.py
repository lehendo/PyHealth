"""Calibration/test re-draws: one trained model per seed, many held-out partitions."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import aggregate, expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.compat import canary_suite
from pyhealth.benchmarks.cpbench.protocol.runner import make_record
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.redraws import calibration_rows
from pyhealth.calib.predictionset import BaseConformal
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP

METRICS = ["accuracy", "miscoverage_overall_ps", "set_size"]


def split_block(ratios=(0.4, 0.6), seed=7):
    return {"class": PatientSplit, "params": {"ratios": list(ratios), "seed": seed}}


def make_evaluation(index=0, *, ratios=(0.4, 0.6), seed=7, fraction=0.5, alpha=0.2, redraw=True):
    protocol = {
        "split": split_block(ratios if redraw else (0.4, 0.4, 0.2), seed),
        "seed": seed,
        "batch_size": 16,
        "device": "cpu",
        "order": "dataset",
        "feedback": "none",
    }
    if redraw:
        protocol["redraw"] = {"index": index, "calibration_fraction": fraction}
    return Evaluation(
        {
            "dataset": {"class": SyntheticDataset, "params": {"seed": 5, "n_train": 60, "n_calibration": 60, "n_test": 30}},
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 2}},
            "method": {
                "class": BaseConformal,
                "params": {"alpha": alpha, "random_state": 17},
                "options": {"calibration_kwargs": {}},
            },
            "metrics": list(METRICS),
            "protocol": protocol,
        }
    )


def patients(split):
    return set(split.patient_to_index)


def load(index, ratios=(0.4, 0.6), seed=7, fraction=0.5):
    ev = make_evaluation(index, ratios=ratios, seed=seed, fraction=fraction)
    return preparation.load_splits(
        ev.params["dataset"],
        ev.params["task"],
        ev.params["protocol"]["split"],
        redraw=ev.params["protocol"]["redraw"],
        seed=seed,
    )


class TestCalibrationRows(unittest.TestCase):
    IDS = [f"p{i // 3}" for i in range(60)]  # 20 patients with 3 rows each

    def mask(self, **kwargs):
        arguments = {"seed": 1, "index": 0, "calibration_fraction": 0.5, **kwargs}
        return calibration_rows(self.IDS, **arguments)

    def test_a_patients_rows_stay_together_and_the_share_is_right(self):
        mask = self.mask(calibration_fraction=0.25)
        for patient in set(self.IDS):
            rows = [i for i, p in enumerate(self.IDS) if p == patient]
            self.assertEqual(len({bool(mask[i]) for i in rows}), 1)
        self.assertEqual(int(mask.sum()), 5 * 3)  # 25% of 20 patients, 3 rows each

    def test_same_arguments_same_assignment(self):
        np.testing.assert_array_equal(self.mask(), self.mask())

    def test_seed_and_index_each_change_the_assignment(self):
        base = self.mask()
        self.assertFalse(np.array_equal(base, self.mask(index=1)))
        self.assertFalse(np.array_equal(base, self.mask(seed=2)))

    def test_assignment_follows_patients_not_row_order(self):
        order = np.random.default_rng(0).permutation(len(self.IDS))
        shuffled = calibration_rows([self.IDS[i] for i in order], seed=1, index=0, calibration_fraction=0.5)
        np.testing.assert_array_equal(shuffled, self.mask()[order])

    def test_both_sides_are_never_empty(self):
        for fraction in (0.001, 0.999):
            mask = calibration_rows(["a", "b", "c"], seed=0, index=0, calibration_fraction=fraction)
            self.assertTrue(0 < mask.sum() < 3, fraction)

    def test_one_patient_is_not_enough(self):
        with self.assertRaisesRegex(ValueError, "at least two patients"):
            calibration_rows(["a", "a"], seed=0, index=0, calibration_fraction=0.5)


class TestLoadSplits(unittest.TestCase):
    def test_pool_is_divided_by_patient_and_training_is_fixed(self):
        first, second = load(0), load(1)
        for splits in (first, second):
            self.assertEqual(patients(splits["calibration"]) | patients(splits["test"]), patients(splits["pool"]))
            self.assertFalse(patients(splits["calibration"]) & patients(splits["test"]))
            self.assertFalse(patients(splits["train"]) & patients(splits["pool"]))
        self.assertEqual(patients(first["train"]), patients(second["train"]))
        self.assertEqual(patients(first["pool"]), patients(second["pool"]))
        self.assertNotEqual(patients(first["calibration"]), patients(second["calibration"]))
        self.assertEqual(patients(first["calibration"]), patients(load(0)["calibration"]))

    def test_calibration_share_is_applied_to_the_pool(self):
        splits = load(0, fraction=0.2)
        pool = len(patients(splits["pool"]))
        self.assertEqual(len(patients(splits["calibration"])), round(0.2 * pool))

    def test_a_validation_part_is_kept(self):
        splits = load(0, ratios=(0.4, 0.2, 0.4))
        self.assertEqual(set(splits), {"train", "validation", "pool", "calibration", "test"})
        self.assertFalse(patients(splits["validation"]) & patients(splits["pool"]))

    def test_a_split_with_four_parts_is_refused(self):
        with self.assertRaisesRegex(ValueError, "with re-draws"):
            load(0, ratios=(0.4, 0.2, 0.2, 0.2))


class TestEvaluateWithRedraws(unittest.TestCase):
    def run_all(self, indices, cache_dir=None, **kwargs):
        evaluations = [make_evaluation(i, **kwargs) for i in indices]
        results = CPBench().evaluate(evaluations, cache_dir=cache_dir)
        out = [results[e] for e in evaluations]
        for result in out:
            self.assertEqual(result.status, "success", result.metadata)
        return out

    def test_one_model_and_one_set_of_pool_outputs_serve_every_redraw(self):
        calls = []
        original = preparation.train_model

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(preparation, "train_model", counting):
                self.run_all(range(5), cache_dir=Path(directory))
            root = Path(directory) / "cpbench"
            checkpoints = [p for p in (root / "checkpoints").iterdir() if p.is_dir()]
            outputs = sorted(p.name for p in (root / "predictions" / "base").rglob("*.npz"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(outputs, ["pool.npz"])

    def test_cached_and_uncached_redraws_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = self.run_all(range(4), cache_dir=Path(directory))
        uncached = self.run_all(range(4))
        for a, b in zip(cached, uncached):
            self.assertEqual(a.metrics, b.metrics)

    def test_redraws_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            results = self.run_all(range(6), cache_dir=Path(directory))
        self.assertGreater(len({tuple(sorted((k, float(v)) for k, v in r.metrics.items())) for r in results}), 1)

    def test_cached_parts_are_the_same_patients_as_the_dataset_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            ev = make_evaluation(3)
            _, splits, model = preparation.prepare_evaluation(
                ev,
                required=("calibration", "test"),
                outputs={"calibration": ("y_prob",), "test": ("y_prob",)},
                cache_dir=Path(directory),
            )
            expected = load(3)
            for role in ("calibration", "test"):
                saved = set(model.predictions[role]["batch:patient_id"].tolist())
                self.assertEqual(saved, patients(expected[role]), role)
                self.assertEqual(len(model.predictions[role]["y_prob"]), len(expected[role]), role)
        self.assertNotIn("pool", splits)

    def test_a_run_without_redraws_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            ev = make_evaluation(redraw=False)
            result = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
            outputs = sorted(p.name for p in (Path(directory) / "cpbench" / "predictions" / "base").rglob("*.npz"))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(outputs, ["calibration.npz", "test.npz"])

    def test_malformed_redraw_blocks_are_rejected(self):
        base = make_evaluation(0)
        for bad in (
            {"index": 0},
            {"index": -1, "calibration_fraction": 0.5},
            {"index": True, "calibration_fraction": 0.5},
            {"index": 0, "calibration_fraction": 1.0},
            {"index": 0, "calibration_fraction": 0.5, "extra": 1},
        ):
            with self.subTest(bad=bad):
                params = copy.deepcopy(dict(base.params))
                params["protocol"]["redraw"] = bad
                with self.assertRaisesRegex(ValueError, "redraw"):
                    CPBench().evaluate([Evaluation(params)])


def document(**overrides):
    base = {
        "name": "unit",
        "seeds": [1, 2],
        "alphas": [0.2],
        "metrics": ["accuracy"],
        "split": {"ratios": [0.4, 0.6]},
        "redraws": {"count": 3, "calibration_fraction": 0.4},
        "methods": [{"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"}],
        "datasets": [
            {
                "name": "synthetic",
                "task": {"class": "examples.cpbench.synthetic_data.SyntheticTask", "params": {"mode": "multiclass"}},
                "models": [
                    {"name": "mlp", "class": "pyhealth.models.MLP", "params": {"embedding_dim": 4, "hidden_dim": 4}, "training": {"epochs": 1}}
                ],
            }
        ],
    }
    base.update(overrides)
    return base


BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {}}}


class TestSuite(unittest.TestCase):
    def test_every_seed_gets_every_redraw(self):
        runs = expand(parse_suite(document()), dataset_blocks=BLOCKS)
        self.assertEqual([(r.seed, r.redraw) for r in runs], [(s, d) for s in (1, 2) for d in range(3)])
        for run in runs:
            protocol = run.evaluation.params["protocol"]
            self.assertEqual(protocol["seed"], run.seed)  # training does not change with the re-draw
            self.assertEqual(protocol["split"]["params"]["seed"], run.seed)
            self.assertEqual(protocol["redraw"], {"index": run.redraw, "calibration_fraction": 0.4})
        seeds_of_methods = [r.evaluation.params["method"]["params"]["random_state"] for r in runs]
        self.assertEqual(len(set(seeds_of_methods)), len(runs))
        self.assertEqual(len({r.cell_key for r in runs}), 1)

    def test_expanded_runs_execute(self):
        runs = expand(parse_suite(document(seeds=[1])), dataset_blocks=BLOCKS)
        with tempfile.TemporaryDirectory() as directory:
            results = CPBench().evaluate([r.evaluation for r in runs], cache_dir=Path(directory))
        self.assertEqual([results[r.evaluation].status for r in runs], ["success"] * 3)

    def test_without_redraws_nothing_is_added(self):
        spec = parse_suite(document(redraws=None, split={"ratios": [0.4, 0.4, 0.2]}))
        runs = expand(spec, dataset_blocks=BLOCKS)
        self.assertIsNone(spec.redraws)
        self.assertEqual([r.redraw for r in runs], [None, None])
        for run in runs:
            self.assertNotIn("redraw", run.evaluation.params["protocol"])
            self.assertEqual(run.evaluation.params["method"]["params"]["random_state"], run.seed)

    def test_the_default_calibration_share_is_half(self):
        self.assertEqual(parse_suite(document(redraws={"count": 2})).redraws.calibration_fraction, 0.5)

    def test_invalid_redraws(self):
        cases = {
            "count 0": {"redraws": {"count": 0}},
            "count too large": {"redraws": {"count": 10001}},
            "count bool": {"redraws": {"count": True}},
            "no count": {"redraws": {"calibration_fraction": 0.5}},
            "unknown key": {"redraws": {"count": 2, "seed": 1}},
            "fraction": {"redraws": {"count": 2, "calibration_fraction": 1.0}},
            "four parts": {"split": {"ratios": [0.25, 0.25, 0.25, 0.25]}},
            "no ratios": {"split": {}},
            "two parts without redraws": {"redraws": None},
        }
        for name, override in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse_suite(document(**override))

    def test_compatibility_canary_uses_one_redraw(self):
        canary = canary_suite(parse_suite(document()))
        self.assertEqual((canary.redraws.count, canary.redraws.calibration_fraction), (1, 0.4))
        self.assertIsNone(canary_suite(parse_suite(document(redraws=None, split={"ratios": [0.4, 0.4, 0.2]}))).redraws)


class TestReporting(unittest.TestCase):
    def setUp(self):
        self.runs = expand(parse_suite(document()), dataset_blocks=BLOCKS)

    def results(self, values):
        return {run.evaluation: Result("success", {"set_size": value}) for run, value in zip(self.runs, values)}

    def test_seeds_are_the_independent_unit(self):
        values = [1.0, 2.0, 3.0, 5.0, 6.0, 7.0]  # seed means 2 and 6
        row = aggregate(self.runs, self.results(values))[0]
        summary = row["metrics"]["set_size"]
        self.assertEqual((summary["mean"], summary["n"], summary["n_draws"]), (4.0, 2, 6))
        self.assertAlmostEqual(summary["std"], np.std([2.0, 6.0], ddof=1))
        self.assertAlmostEqual(summary["draw_std"], np.std(values, ddof=1))
        self.assertEqual(row["n_expected"], 6)
        self.assertTrue(row["complete"])

    def test_a_seed_with_more_successful_draws_does_not_weigh_more(self):
        results = self.results([1.0, 1.0, 1.0, 9.0, 9.0, 9.0])
        for run in self.runs[1:3]:  # seed 1 keeps one draw only
            results[run.evaluation] = Result("failed", {}, {"error_type": "KeyError", "error": "private"})
        row = aggregate(self.runs, results)[0]
        self.assertEqual(row["metrics"]["set_size"]["mean"], 5.0)
        self.assertEqual(
            row["failures"],
            [{"seed": 1, "error_type": "KeyError", "redraw": 1}, {"seed": 1, "error_type": "KeyError", "redraw": 2}],
        )
        self.assertFalse(row["complete"])

    def test_missing_seeds_are_listed_once(self):
        results = self.results([1.0] * 6)
        for run in self.runs[3:]:
            del results[run.evaluation]
        row = aggregate(self.runs, results)[0]
        self.assertEqual((row["missing_seeds"], row["n_missing"]), ([2], 3))

    def test_undefined_values_are_counted_per_draw(self):
        row = aggregate(self.runs, self.results([np.nan, 2.0, 2.0, np.nan, 4.0, 4.0]))[0]
        summary = row["metrics"]["set_size"]
        self.assertEqual((summary["n_nan"], summary["mean"]), (2, 3.0))

    def test_records_name_the_redraw(self):
        record = make_record(self.runs[4], Result("success", {"set_size": 1.0}), 0.1)
        self.assertEqual((record["seed"], record["redraw"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
