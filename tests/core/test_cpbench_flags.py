"""Naming a run with command-line flags: what is accepted, what is rejected, and real runs."""

import argparse
import contextlib
import glob
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.benchmarks.cpbench.adapters.requirements import (
    REQUIREMENTS,
    supported_kinds,
    task_kind,
)
from pyhealth.benchmarks.cpbench.cli import main
from pyhealth.benchmarks.cpbench.flags import (
    _check_kind,
    _static_kind,
    add_selection_flags,
    method_catalogue,
    suite_from_flags,
)
from pyhealth.benchmarks.cpbench.protocol import load_suite, resolve
from pyhealth.benchmarks.cpbench.protocol.timing import method_timing
from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset import LABEL, BaseConformal
from pyhealth.models import BaseModel

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core" / "mimic3demo"
SUITES = Path(resolve("pyhealth.benchmarks.cpbench").__file__).parent / "configs" / "suites"
MORTALITY = ["--dataset", "mimic3", "--task", "MortalityPredictionMIMIC3", "--model", "RNN"]
LOS = ["--dataset", "mimic4", "--task", "LengthOfStayRegressionMIMIC4", "--model", "RNN"]


class NoEmbedding(BaseModel):
    """A classifier that never returns embeddings."""

    def __init__(self, dataset):
        super().__init__(dataset)
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        n = len(kwargs[self.label_keys[0]])
        logit = self.weight.expand(n, 1)
        y_true = kwargs[self.label_keys[0]].to(self.device)
        return {"logit": logit, "y_prob": torch.sigmoid(logit), "y_true": y_true,
                "loss": torch.nn.functional.binary_cross_entropy_with_logits(logit, y_true)}


def select(*flags):
    parser = argparse.ArgumentParser()
    add_selection_flags(parser)
    return suite_from_flags(parser.parse_args(list(flags)))


def cli(*arguments):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(arguments))
    return code, out.getvalue(), err.getvalue()


class TestRequirements(unittest.TestCase):
    def test_every_method_says_what_it_applies_to(self):
        self.assertEqual(set(REQUIREMENTS), set(ADAPTERS))

    def test_every_packaged_suite_passes_the_check(self):
        paths = sorted(SUITES.glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            suite = load_suite(path)
            methods = {m.name: resolve(m.cls) for m in suite.methods}
            for entry in suite.datasets:
                task = resolve(entry.task.path)
                kind = _static_kind(task, entry.task.params)
                chosen = {n: c for n, c in methods.items() if entry.methods is None or n in entry.methods}
                with self.subTest(suite=path.stem, task=task.__name__):
                    # suites run binary tasks with every method, and record what fails
                    if kind == "binary":
                        chosen = {n: c for n, c in chosen.items() if "binary" in supported_kinds(c)}
                    _check_kind(chosen, kind, task.__name__)

    def test_task_kinds(self):
        for name, kind in (
            ("MortalityPredictionMIMIC3", "binary"),
            ("LengthOfStayPredictionMIMIC3", "multiclass"),
            ("DrugRecommendationMIMIC3", "multilabel"),
            ("LengthOfStayRegressionMIMIC3", "regression"),
            ("SurvivalTimeToEventSupport2", "survival"),
            ("SleepEDFForecasting", "forecast"),
            ("EHRSequenceGenerationMIMIC4", "generation"),
            ("KiTS23Segmentation", "segmentation"),
        ):
            with self.subTest(task=name):
                self.assertEqual(task_kind(resolve(f"pyhealth.tasks.{name}")), kind)

    def test_binary_follows_the_rule_of_set_predictor(self):
        for cls in ADAPTERS:
            if issubclass(cls, SetPredictor) and "binary" in supported_kinds(cls):
                with self.subTest(method=cls.__name__):
                    self.assertIs(cls.forward, SetPredictor.forward)

    def test_timing_leaves_binary_models_usable(self):
        model = mock.Mock(spec=["mode"])
        model.mode = "binary"
        for cls in (LABEL, BaseConformal):
            with self.subTest(method=cls.__name__), method_timing(cls):
                self.assertIs(cls.forward, SetPredictor.forward)


class TestFlags(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_names_ignore_case_and_scores_are_methods(self):
        suite = select("--dataset", "MIMIC3", "--task", "mortalitypredictionmimic3", "--model", "rnn",
                       "--method", "label", "APS", "--device", "cpu").suite
        self.assertEqual([m.name for m in suite.methods], ["LABEL", "aps"])
        self.assertEqual(suite.methods[1].params, {"score_type": "aps"})
        self.assertEqual((suite.seeds, suite.alphas, suite.split.ratios), ((0,), (0.1,), (0.6, 0.2, 0.2)))
        self.assertEqual(suite.datasets[0].models[0].name, "RNN")
        self.assertIn("aps", method_catalogue())

    def test_several_values_run_every_variant(self):
        suite = select(*MORTALITY, "--method", "SCRIB", "LabelShift", "--risk", "0.1", "0.2",
                       "--target-label-dist", "bbse", "--alpha", "0.1", "0.05", "--seed", "1", "2").suite
        self.assertEqual([m.name for m in suite.methods], ["SCRIB[risk=0.1]", "SCRIB[risk=0.2]", "LabelShift"])
        self.assertEqual(suite.methods[2].options, {"target_label_dist": "bbse"})
        self.assertEqual((suite.seeds, suite.alphas), ((1, 2), (0.1, 0.05)))

    def test_settings_reach_their_model_or_method(self):
        suite = select(*MORTALITY, "MLP", "--method", "NeighborhoodLabel", "DeepEnsemble",
                       "--model-arg", "RNN.hidden_dim=32", "--model-arg", "embedding_dim=16",
                       "--tune", "NeighborhoodLabel.lambda_L=10,100", "--ensemble-size", "3",
                       "--epochs", "2", "--train-arg", "optimizer_params={lr: 1e-3}").suite
        rnn, mlp = suite.datasets[0].models
        self.assertEqual(rnn.params, {"hidden_dim": 32, "embedding_dim": 16})
        self.assertEqual(mlp.params, {"embedding_dim": 16})
        self.assertEqual(rnn.training, {"optimizer_params": {"lr": "1e-3"}, "epochs": 2})
        neighborhood, ensemble = suite.methods
        self.assertEqual(neighborhood.tune, {"lambda_L": [10, 100]})
        self.assertEqual(ensemble.options, {"ensemble": {"size": 3}})
        self.assertEqual(suite.split.ratios, (0.6, 0.1, 0.15, 0.15))  # tuning needs a validation part

    def test_redraws_and_groups(self):
        suite = select(*MORTALITY, "--method", "GroupConditionalConformal", "--group-key", "sex",
                       "--attribute", "sex=patients.gender", "--redraws", "10").suite
        entry = suite.datasets[0]
        self.assertEqual(entry.attributes, {"sex": "patients.gender"})
        self.assertEqual(entry.subgroups, ("sex",))
        self.assertEqual((suite.redraws.count, suite.split.ratios), (10, (0.6, 0.1, 0.3)))

    def test_choices_that_cannot_work_are_rejected(self):
        cases = [
            (MORTALITY + ["--method", "EnbPI"], "EnbPI cannot be used with .* a binary task"),
            (LOS + ["--method", "LABEL"], "LABEL cannot be used with .* a regression task"),
            (MORTALITY + ["--method", "LearnThenTest"], "a binary task"),
            (MORTALITY + ["--method", "ConformalLanguageModeling"], "a binary task"),
            (MORTALITY + ["--method", "LABLE"], "unknown method 'LABLE'. Did you mean: LABEL"),
            (MORTALITY[:-1] + ["RNNN", "--method", "LABEL"], "unknown model 'RNNN'. Did you mean: RNN"),
            (["--dataset", "mimc4"] + MORTALITY[2:] + ["--method", "LABEL"], "unknown dataset .*mimic4"),
            (MORTALITY + ["--method", "SCRIB"], "add --risk"),
            (MORTALITY + ["--method", "LabelShift"], "add --target-label-dist"),
            (MORTALITY + ["--method", "GroupConditionalConformal"], "add --group-key"),
            (MORTALITY + ["--method", "LABEL", "--risk", "0.1"], "--risk applies only to SCRIB"),
            (MORTALITY + ["--method", "SCRIB", "--risk", "0.1", "--alpha", "0.1"], "--alpha does not apply"),
            (MORTALITY + ["--method", "LABEL", "LABEL"], "names LABEL twice"),
            (MORTALITY + ["--method", "LABEL", "--model-arg", "hidden_dim"], "KEY=VALUE"),
            (MORTALITY + ["--method", "LABEL", "--method-arg", "bogus=1"], "takes 'bogus'"),
            (MORTALITY + ["--method", "LABEL", "--calibrate-on", "pool"], "needs --redraws"),
            (MORTALITY + ["--method", "NeighborhoodLabel", "--tune", "lambda_L=1,2",
                          "--ratios", "0.6", "0.2", "0.2"], "--tune needs a validation part"),
            (MORTALITY + ["--method", "ConformalOutlierDetector"], "--calibrate-on source"),
            (MORTALITY, "missing --method"),
        ]
        for flags, message in cases:
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                select(*flags)


class TestCommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache, self.out = str(self.root / "cache"), str(self.root / "out")
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in [k for k in os.environ if k.startswith("CPBENCH_")]:
            os.environ.pop(name)
        self.flags = ["--dataset", "mimic3", "--profile", "smoke", "--task", "MortalityPredictionMIMIC3",
                      "--data", str(DEMO), "--device", "cpu", "--cache", self.cache]

    def records(self):
        return [json.loads(Path(p).read_text()) for p in glob.glob(f"{self.out}/runs/*.json")]

    def test_list_methods(self):
        code, out, _ = cli("list-methods")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"LabelShift\s+binary, multiclass\s+needs --target-label-dist")
        self.assertRegex(out, r"aps\s+binary, multiclass\s+BaseConformal with the aps score")

    def test_run_report_and_the_saved_suite(self):
        saved = str(self.root / "suite.yaml")
        flags = self.flags + ["--model", "RNN", "--method", "LABEL", "aps", "--alpha", "0.2", "--epochs", "1"]
        code, out, err = cli("run", *flags, "--out", self.out, "--save-suite", saved)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 ran (2 succeeded, 0 failed)", out)
        self.assertRegex(out, r"LABEL / RNN alpha=0.2 \(1/1 runs\): accuracy=")
        self.assertEqual({r["status"] for r in self.records()}, {"success"})

        code, out, err = cli("report", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 cells, 2 complete", out)

        self.assertEqual(yaml.safe_load(Path(saved).read_text())["name"], "command-line")
        code, out, err = cli("run", "--suite", saved, "--data", str(DEMO), "--cache", self.cache,
                             "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 already done, 0 ran", out)

    def test_a_dataset_outside_the_registry(self):
        flags = ["--dataset", "MIMIC3Dataset", "--profile", "smoke", "--data", str(DEMO),
                 "--dataset-arg", "tables=[diagnoses_icd, procedures_icd, prescriptions]",
                 "--task", "MortalityPredictionMIMIC3", "--model", "RNN", "--method", "LABEL",
                 "--epochs", "1", "--device", "cpu", "--cache", self.cache]
        code, out, err = cli("run", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("1 ran (1 succeeded, 0 failed)", out)
        code, _, err = cli("check", *flags, "--save-suite", str(self.root / "no.yaml"))
        self.assertEqual(code, 1)
        self.assertIn("cannot describe a dataset configured by flags", err)

    def test_what_only_the_data_shows_stops_before_training(self):
        cases = [
            (["--model", "TorchvisionModel", "--model-arg", "model_name=resnet18",
              "--model-arg", "model_config={}", "--method", "LABEL"],
             "model TorchvisionModel does not work with MortalityPredictionMIMIC3"),
            (["--model", f"{__name__}.NoEmbedding", "--method", "NeighborhoodLabel"],
             "NeighborhoodLabel need embeddings"),
            (["--model", "RNN", "--method", "GroupConditionalConformal", "--group-key", "sex"],
             "no field 'sex'; add it with --attribute"),
        ]
        for flags, message in cases:
            with self.subTest(message=message):
                with mock.patch("pyhealth.benchmarks.cpbench.cli.run_suite") as run_suite:
                    code, _, err = cli("run", *self.flags, *flags, "--out", self.out)
                self.assertEqual(code, 1)
                self.assertRegex(err, message)
                run_suite.assert_not_called()

    def test_flags_cannot_be_mixed_with_a_suite(self):
        code, _, err = cli("run", "--suite", "smoke", "--alpha", "0.2", "--out", self.out, "--cache", self.cache)
        self.assertEqual(code, 1)
        self.assertIn("--alpha cannot be combined with --suite", err)


if __name__ == "__main__":
    unittest.main()
