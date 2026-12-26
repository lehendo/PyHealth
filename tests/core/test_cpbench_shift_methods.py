"""CoDrug, KMM-CP and the classifier weights of CovariateLabel through CPBench."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import (
    ADAPTERS,
    codrug,
    covariate_label,
    kmm_cp,
)
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import prepare_evaluation
from pyhealth.calib.predictionset import KMMCP, CoDrug, CovariateLabel
from pyhealth.calib.predictionset.covariate import (
    fit_classifier_weights,
    kmm_cp_weights,
)
from pyhealth.datasets import get_dataloader
from pyhealth.models import MLP
from tests.core.test_cpbench import evaluation
from tests.core.test_cpbench_covariate import native_embeddings

METRICS = ["accuracy", "set_size", "miscoverage_overall_ps"]
MODEL = {"embedding_dim": 4, "hidden_dim": 4}


def make(method, params=None, options=None):
    return evaluation(
        method,
        model_class=MLP,
        model_params=MODEL,
        method_params={"alpha": 0.2, "random_state": 42, **(params or {})},
        options=options,
        metrics=METRICS,
    )


def sets_and_truth(ev, build):
    """Run ``build(model, splits)`` directly and return the sets on the test split."""
    with _seeded(ev.params["protocol"]["seed"]):
        _, splits, model = prepare_evaluation(ev, required=("calibration", "test"))
        size = ev.params["protocol"].get("batch_size", 32)
        method = build(model, splits, size)
        batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
        with torch.no_grad():
            sets = method(x=batch["x"])["y_predset"].numpy()
    return sets, batch["label"].numpy()


class TestShiftMethods(unittest.TestCase):
    def assert_matches(self, result, sets, truth):
        self.assertEqual(result.status, "success", result.metadata)
        for name, value in (
            ("set_size", sets.sum(1).mean()),
            ("miscoverage_overall_ps", 1 - sets[np.arange(len(truth)), truth].mean()),
        ):
            self.assertAlmostEqual(float(result.metrics[name]), value, msg=name)

    def test_the_classes_are_registered_with_their_own_adapters(self):
        self.assertIs(ADAPTERS[CoDrug], codrug)
        self.assertIs(ADAPTERS[KMMCP], kmm_cp)
        self.assertIs(ADAPTERS[CovariateLabel], covariate_label)

    def test_required_outputs_follow_the_method(self):
        self.assertEqual(kmm_cp.required_model_outputs(make(KMMCP))["test"], ("y_prob", "embed"))
        self.assertEqual(codrug.required_model_outputs(make(CoDrug))["test"], ("y_prob",))
        embed = make(CoDrug, {"input": "embed"})
        self.assertEqual(codrug.required_model_outputs(embed)["calibration"], ("y_prob", "embed"))
        logistic = make(CovariateLabel, options={"weights": "logistic"})
        self.assertEqual(covariate_label.required_model_outputs(logistic)["test"], ("y_prob", "embed"))

    def test_kmm_cp_matches_the_method_run_directly(self):
        params = {"permutations": 10, "weight_bound": 5.0}
        ev = make(KMMCP, params)
        with tempfile.TemporaryDirectory() as directory:
            cached = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
        result = CPBench().evaluate([ev])[ev]

        def build(model, splits, size):
            cal = native_embeddings(model, splits["calibration"], size)
            test = native_embeddings(model, splits["test"], size)
            weights, _ = kmm_cp_weights(cal, test, 5.0, permutations=10, random_state=42)
            method = KMMCP(model, **ev.params["method"]["params"])
            method.calibrate(splits["calibration"], cal_embeddings=cal, test_embeddings=test, cal_weights=weights)
            return method.eval()

        sets, truth = sets_and_truth(ev, build)
        self.assert_matches(result, sets, truth)
        self.assert_matches(cached, sets, truth)

    def test_codrug_matches_the_method_run_directly(self):
        ev = make(CoDrug, {"folds": 3})
        result = CPBench().evaluate([ev])[ev]

        def build(model, splits, size):
            method = CoDrug(model, **ev.params["method"]["params"])
            method.calibrate(splits["calibration"], test_dataset=splits["test"])
            return method.eval()

        sets, truth = sets_and_truth(ev, build)
        self.assert_matches(result, sets, truth)

    def test_codrug_on_embeddings_and_mondrian_kmm_cp_run(self):
        for ev in (make(CoDrug, {"folds": 3, "input": "embed"}), make(KMMCP, {"mondrian": True, "permutations": 5}),
                   make(KMMCP, {"permutations": 5, "bandwidth_multipliers": (1.0,)})):
            result = CPBench().evaluate([ev])[ev]
            self.assertEqual(result.status, "success", result.metadata)

    def test_classifier_weights_match_the_method_run_directly(self):
        ev = make(CovariateLabel, options={"weights": "logistic"})
        with tempfile.TemporaryDirectory() as directory:
            cached = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
        result = CPBench().evaluate([ev])[ev]

        def build(model, splits, size):
            cal = native_embeddings(model, splits["calibration"], size)
            test = native_embeddings(model, splits["test"], size)
            reference, weight = fit_classifier_weights(cal, test)
            method = CovariateLabel(model, kde_cal=reference, kde_test=weight, **ev.params["method"]["params"])
            method.calibrate(splits["calibration"], cal_embeddings=cal)
            return _WithRows(method.eval(), test)

        sets, truth = sets_and_truth(ev, build)
        self.assert_matches(result, sets, truth)
        self.assert_matches(cached, sets, truth)

    def test_the_empty_calibration_kwargs_cpbench_adds_are_accepted(self):
        for method, params in ((CoDrug, {"folds": 3}), (KMMCP, {"permutations": 5})):
            ev = make(method, params, options={"calibration_kwargs": {}})
            result = CPBench().evaluate([ev])[ev]
            self.assertEqual(result.status, "success", result.metadata)
        with self.assertRaises(TypeError):
            kmm_cp.run(make(KMMCP, options={"calibration_kwargs": {"cal_weights": 1}}), None)

    def test_unknown_options_and_weights_are_rejected(self):
        with self.assertRaises(TypeError):
            kmm_cp.run(make(KMMCP, options={"weights": "kmm"}), None)
        with self.assertRaises(TypeError):
            codrug.run(make(CoDrug, options={"x": 1}), None)
        bad = CPBench().evaluate([make(CovariateLabel, options={"weights": "svm"})])
        self.assertEqual(next(iter(bad.values())).status, "failed")

    def test_selective_kmm_cp_scores_the_kept_test_points_only(self):
        from pyhealth.calib.predictionset.covariate import skmm_cp_weights

        ev = make(KMMCP, {"selective": True, "permutations": 10, "weight_bound": 5.0})
        with tempfile.TemporaryDirectory() as directory:
            cached = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
            again = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
        result = CPBench().evaluate([ev])[ev]
        kept = {}

        def build(model, splits, size):
            cal = native_embeddings(model, splits["calibration"], size)
            test = native_embeddings(model, splits["test"], size)
            weights, _, mask = skmm_cp_weights(cal, test, 5.0, permutations=10, random_state=42)
            kept["mask"] = mask
            method = KMMCP(model, **ev.params["method"]["params"])
            method.calibrate(splits["calibration"], cal_embeddings=cal, test_embeddings=test,
                             cal_weights=weights, selected=mask)
            return method.eval()

        sets, truth = sets_and_truth(ev, build)
        mask = kept["mask"]
        for observed in (result, cached, again):
            self.assert_matches(observed, sets[mask], truth[mask])
            self.assertEqual(observed.metadata["n_kept"], int(mask.sum()))
            self.assertEqual(observed.metadata["n_test_all"], len(mask))
            self.assertAlmostEqual(observed.metadata["fraction_kept"], mask.mean())

    def test_selective_kmm_cp_with_worst_slab_coverage(self):
        ev = make(KMMCP, {"selective": True, "permutations": 5, "weight_bound": 5.0})
        ev = Evaluation({**ev.params, "metrics": [*ev.params["metrics"], "worst_slab_coverage"]})
        with tempfile.TemporaryDirectory() as directory:
            result = CPBench().evaluate([ev], cache_dir=Path(directory))[ev]
            self.assertEqual(result.status, "success", result.metadata)
            with np.load(result.artifact) as saved:
                rows = saved["stream_position_row"]
                self.assertEqual(len(rows), len(saved["y_true"]))
                self.assertEqual(len(rows), result.metadata["n_kept"])
        self.assertIn("worst_slab_coverage", result.metrics)


class _WithRows:
    """Call a covariate predictor with the test embeddings of the batch."""

    def __init__(self, method, embeddings):
        self.method, self.embeddings = method, embeddings

    def __call__(self, **batch):
        return self.method(test_embeddings=self.embeddings, **batch)


if __name__ == "__main__":
    unittest.main()
