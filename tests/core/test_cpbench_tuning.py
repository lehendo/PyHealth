"""Method parameters are chosen on the tune part only, then the method runs as usual."""

import copy
import tempfile
import unittest
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.tuning import candidates, run_tuned
from tests.core.test_cpbench_redraws import BLOCKS, document, make_evaluation, patients

RATIOS = (0.4, 0.3, 0.3)  # training, tune, pool
GRID = {"raps_lambda": [0.0, 5.0], "raps_kreg": [1, 3]}


def tuned(grid=GRID, *, ratios=RATIOS, redraw=True, index=0, tuning=None):
    params = copy.deepcopy(dict(make_evaluation(index, ratios=ratios, redraw=redraw).params))
    if not redraw:
        params["protocol"]["split"]["params"]["ratios"] = list(ratios)
    params["method"]["params"].update(score_type="raps")
    if grid:
        params["method"]["options"]["tune"] = copy.deepcopy(grid)
    if tuning is not None:
        params["protocol"]["tuning"] = tuning
    return Evaluation(params)


class ConformalRiskControl:
    """Stands in for the method of that name: the rule goes by class name."""


class TestRunTuned(unittest.TestCase):
    def run_with(self, sizes, grid=GRID, fail=None, misses=None, evaluation=None):
        seen = []

        def run(evaluation, cache_dir):
            params = evaluation.params
            chosen = {k: params["method"]["params"].get(k) for k in grid}
            seen.append((params["protocol"].get("tuning", False), chosen, list(params["metrics"]),
                         "tune" in params["method"]["options"], cache_dir))
            if fail == chosen and params["protocol"].get("tuning"):
                return Result("failed", {}, {"error": "boom", "error_type": "KeyError"})
            key = tuple(chosen.values())
            metrics = {"set_size": sizes.get(key, 9.0), "miscoverage_overall_ps": (misses or {}).get(key, 0.0)}
            return Result("success", metrics, {"class_labels": [0]})

        return run_tuned(evaluation or tuned(grid), "cache", run), seen

    def test_candidates_are_the_full_grid_in_order(self):
        self.assertEqual(
            candidates(GRID),
            [{"raps_lambda": 0.0, "raps_kreg": 1}, {"raps_lambda": 0.0, "raps_kreg": 3},
             {"raps_lambda": 5.0, "raps_kreg": 1}, {"raps_lambda": 5.0, "raps_kreg": 3}],
        )

    def test_smallest_set_size_wins_and_the_final_run_uses_it(self):
        result, seen = self.run_with({(0.0, 1): 2.0, (0.0, 3): 1.5, (5.0, 1): 1.2, (5.0, 3): 1.4})
        self.assertEqual(result.metadata["tuned_params"], {"raps_lambda": 5.0, "raps_kreg": 1})
        self.assertEqual(result.metadata["class_labels"], [0])
        self.assertEqual(len(seen), 5)
        for tuning, _, metrics, has_grid, cache in seen[:4]:
            self.assertEqual((tuning, has_grid, cache), (True, False, "cache"))
            self.assertEqual(metrics, ["set_size", "miscoverage_overall_ps"])
        final = seen[4]
        self.assertEqual((final[0], final[1], final[3]), (False, {"raps_lambda": 5.0, "raps_kreg": 1}, False))
        self.assertNotEqual(final[2], ["set_size"])

    def test_a_candidate_cannot_win_by_covering_less(self):
        alpha = tuned().params["method"]["params"]["alpha"]
        sizes = {(0.0, 1): 2.0, (0.0, 3): 1.0, (5.0, 1): 1.5, (5.0, 3): 1.1}
        misses = {(0.0, 3): alpha + 0.2, (5.0, 3): alpha + 0.01, (5.0, 1): alpha, (0.0, 1): 0.0}
        result, _ = self.run_with(sizes, misses=misses)
        # the two smallest under-cover; of those that reach the target, 1.5 beats 2.0
        self.assertEqual(result.metadata["tuned_params"], {"raps_lambda": 5.0, "raps_kreg": 1})
        self.assertTrue(result.metadata["tuned_coverage_met"])

    def test_when_none_reaches_the_target_the_closest_wins(self):
        alpha = tuned().params["method"]["params"]["alpha"]
        sizes = {(0.0, 1): 1.0, (0.0, 3): 3.0, (5.0, 1): 2.0, (5.0, 3): 2.5}
        misses = {(0.0, 1): alpha + 0.3, (0.0, 3): alpha + 0.05, (5.0, 1): alpha + 0.05, (5.0, 3): alpha + 0.2}
        result, _ = self.run_with(sizes, misses=misses)
        self.assertEqual(result.metadata["tuned_params"], {"raps_lambda": 5.0, "raps_kreg": 1})
        self.assertFalse(result.metadata["tuned_coverage_met"])

    def test_methods_of_another_risk_or_without_alpha_use_size_alone(self):
        for change in ({"class": ConformalRiskControl}, {"params": {"score_type": "raps"}}):
            with self.subTest(change=list(change)):
                params = copy.deepcopy(dict(tuned().params))
                params["method"].update(change)
                result, seen = self.run_with(
                    {(5.0, 3): 1.0}, misses={(5.0, 3): 0.9}, evaluation=Evaluation(params)
                )
                self.assertEqual(result.metadata["tuned_params"], {"raps_lambda": 5.0, "raps_kreg": 3})
                self.assertNotIn("tuned_coverage_met", result.metadata)
                self.assertEqual(seen[0][2], ["set_size"])

    def test_ties_take_the_first_candidate(self):
        result, _ = self.run_with({})
        self.assertEqual(result.metadata["tuned_params"], {"raps_lambda": 0.0, "raps_kreg": 1})

    def test_a_failing_candidate_stops_the_run(self):
        with self.assertRaisesRegex(ValueError, "tuning candidate .* failed: boom"):
            self.run_with({}, fail={"raps_lambda": 5.0, "raps_kreg": 1})

    def test_without_a_grid_the_evaluation_runs_once_unchanged(self):
        calls = []
        evaluation = tuned(None)
        run_tuned(evaluation, None, lambda e, c: calls.append(e) or "result")
        self.assertEqual(calls, [evaluation])


class TestTuningData(unittest.TestCase):
    def splits(self, evaluation):
        protocol = evaluation.params["protocol"]
        return preparation.load_splits(
            evaluation.params["dataset"], evaluation.params["task"], protocol["split"],
            redraw=protocol.get("redraw"), seed=protocol["seed"], tuning=protocol.get("tuning", False),
        )

    def test_both_halves_come_from_the_tune_part_only(self):
        for redraw, ratios in ((True, RATIOS), (False, (0.4, 0.2, 0.2, 0.2))):
            with self.subTest(redraw=redraw):
                splits = self.splits(tuned(redraw=redraw, ratios=ratios, tuning=True))
                half_a, half_b = patients(splits["calibration"]), patients(splits["test"])
                self.assertEqual(half_a | half_b, patients(splits["validation"]))
                self.assertFalse(half_a & half_b)
                self.assertFalse((half_a | half_b) & patients(splits["train"]))
        final = self.splits(tuned())
        tune = self.splits(tuned(tuning=True))
        self.assertFalse(patients(tune["validation"]) & (patients(final["calibration"]) | patients(final["test"])))

    def test_uncached_preparation_hands_the_adapter_the_tune_halves(self):
        # If the tuning flag were lost, candidates would be scored on calibration and test data.
        evaluation = tuned(tuning=True)
        _, splits, _ = preparation.prepare_evaluation(evaluation, required=("calibration", "test"))
        expected = self.splits(evaluation)
        for role in ("calibration", "test"):
            self.assertEqual(patients(splits[role]), patients(expected[role]), role)
        self.assertEqual(
            patients(splits["calibration"]) | patients(splits["test"]), patients(expected["validation"])
        )

    def test_cached_halves_are_the_same_patients(self):
        evaluation = tuned(tuning=True)
        with tempfile.TemporaryDirectory() as directory:
            _, _, model = preparation.prepare_evaluation(
                evaluation, required=("calibration", "test"),
                outputs={"calibration": ("y_prob",), "test": ("y_prob",)}, cache_dir=Path(directory),
            )
        expected = self.splits(evaluation)
        for role in ("calibration", "test"):
            self.assertEqual(set(model.predictions[role]["batch:patient_id"].tolist()), patients(expected[role]), role)
            self.assertEqual(len(model.predictions[role]["y_prob"]), len(expected[role]), role)

    def test_a_split_without_a_tune_part_is_refused(self):
        for redraw, ratios in ((True, (0.4, 0.6)), (False, (0.4, 0.4, 0.2))):
            with self.subTest(redraw=redraw), self.assertRaisesRegex(ValueError, "validation part"):
                self.splits(tuned(redraw=redraw, ratios=ratios, tuning=True))


class TestEndToEnd(unittest.TestCase):
    def evaluate(self, evaluation, cache_dir=None):
        result = CPBench().evaluate([evaluation], cache_dir=cache_dir)[evaluation]
        self.assertEqual(result.status, "success", result.metadata)
        return result

    def test_the_choice_matches_running_every_candidate_on_the_tune_halves(self):
        grid = {"score_type": ["aps", "threshold", "saps"]}
        result = self.evaluate(tuned(grid))
        scores = []
        for candidate in candidates(grid):
            params = copy.deepcopy(dict(tuned(None, tuning=True).params))
            params["method"]["params"].update(candidate)
            params["metrics"] = ["set_size", "miscoverage_overall_ps"]
            metrics = self.evaluate(Evaluation(params)).metrics
            shortfall = max(0.0, float(metrics["miscoverage_overall_ps"]) - params["method"]["params"]["alpha"] - 1e-9)
            scores.append(((shortfall, float(metrics["set_size"])), candidate))
        key, best = min(scores, key=lambda s: s[0])
        self.assertEqual(result.metadata["tuned_params"], best)
        self.assertEqual(result.metadata["tuned_coverage_met"], key[0] == 0.0)
        self.assertGreater(len({s for s, _ in scores}), 1)  # the grid actually matters here
        self.assertNotEqual(result.metadata["tuned_params"], candidates(grid)[0])  # not just a tie

    def test_tuned_run_equals_a_run_with_the_chosen_values(self):
        result = self.evaluate(tuned())
        params = copy.deepcopy(dict(tuned(None).params))
        params["method"]["params"].update(result.metadata["tuned_params"])
        self.assertEqual(self.evaluate(Evaluation(params)).metrics, result.metrics)

    def test_cached_tuning_trains_once_and_agrees(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = self.evaluate(tuned(), Path(directory))
            checkpoints = [p for p in (Path(directory) / "cpbench" / "checkpoints").iterdir() if p.is_dir()]
        direct = self.evaluate(tuned())
        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(cached.metrics, direct.metrics)
        self.assertEqual(cached.metadata["tuned_params"], direct.metadata["tuned_params"])

    def test_protocol_tuning_must_be_a_boolean(self):
        with self.assertRaisesRegex(ValueError, "protocol.tuning"):
            CPBench().evaluate([tuned(tuning="yes")])


class TestSuite(unittest.TestCase):
    def suite(self, **method):
        entry = {"name": "raps", "class": "pyhealth.calib.predictionset.BaseConformal",
                 "params": {"score_type": "raps"}, **method}
        return parse_suite(document(methods=[entry], split={"ratios": list(RATIOS)}))

    def test_the_grid_reaches_the_method_options(self):
        runs = expand(self.suite(tune={"raps_lambda": [0.1, 1.0]}), dataset_blocks=BLOCKS)
        for run in runs:
            method = run.evaluation.params["method"]
            self.assertEqual(method["options"]["tune"], {"raps_lambda": [0.1, 1.0]})
            self.assertNotIn("raps_lambda", method["params"])
        plain = expand(self.suite(), dataset_blocks=BLOCKS)
        self.assertNotIn("tune", plain[0].evaluation.params["method"]["options"])

    def test_invalid_grids(self):
        for bad in ({}, {"raps_lambda": []}, {"raps_lambda": 0.1}, ["raps_lambda"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "tune"):
                self.suite(tune=bad)
        with self.assertRaisesRegex(ValueError, "beside options"):
            self.suite(options={"tune": {"raps_lambda": [1]}})

    def test_untunable_names_are_refused_at_expansion(self):
        for name in ("nope", "score_type", "alpha", "random_state"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "cannot tune"):
                expand(self.suite(tune={name: [1]}), dataset_blocks=BLOCKS)


if __name__ == "__main__":
    unittest.main()
