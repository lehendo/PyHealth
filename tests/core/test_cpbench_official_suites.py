"""The packaged HealthCP-Bench suites parse, name real classes and expand."""

import inspect
import unittest
from pathlib import Path

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.benchmarks.cpbench.protocol import expand, load_suite, resolve
from pyhealth.benchmarks.cpbench.protocol.spec import default_suite_path
from pyhealth.benchmarks.cpbench.registry.datasets import load_specs

NAMES = sorted(p.stem for p in default_suite_path("x").parent.glob("healthcp_*.yaml"))


def blocks(suite):
    """Stand-in dataset blocks, so expansion needs no data."""
    return {d.name: {"class": dict, "params": {"name": d.name}} for d in suite.datasets}


class TestOfficialSuites(unittest.TestCase):
    def test_the_suites_exist(self):
        self.assertEqual(NAMES, [
            "healthcp_ehr_classification", "healthcp_generation", "healthcp_imaging_classification",
            "healthcp_multilabel", "healthcp_regression", "healthcp_regression_eicu", "healthcp_regression_mimic3",
            "healthcp_shift_chestxray14_to_mimic_cxr",
            "healthcp_shift_eicu_midwest",
            "healthcp_shift_eicu_northeast", "healthcp_shift_eicu_south", "healthcp_shift_eicu_west",
            "healthcp_shift_mimic4_temporal", "healthcp_shift_mimic4_to_eicu", "healthcp_signal_classification",
            "healthcp_sleep_staging",
        ])

    def test_every_suite_follows_the_protocol_and_names_real_things(self):
        specs = load_specs()
        for name in NAMES:
            with self.subTest(suite=name):
                suite = load_suite(default_suite_path(name))
                self.assertEqual(suite.name, name)
                self.assertEqual(list(suite.seeds), [42, 43, 44, 45, 46])
                alphas = [0.1, 0.2, 0.3, 0.4, 0.5] if name == "healthcp_generation" else [0.01, 0.05, 0.1, 0.2]
                self.assertEqual(list(suite.alphas), alphas)
                self.assertEqual(suite.redraws.count, 10)
                self.assertEqual(suite.device, "cuda")
                for method in suite.methods:
                    cls = resolve(method.cls)
                    self.assertIn(cls, ADAPTERS, method.name)
                    accepted = inspect.signature(cls.__init__).parameters
                    unknown = set(method.params) | set(method.tune)
                    self.assertFalse(unknown - set(accepted), method.name)
                declared = {m.name for m in suite.methods}
                for entry in suite.datasets:
                    self.assertIn(entry.name, specs)
                    resolve(entry.task.path)
                    for model in entry.models:
                        resolve(model.cls)
                    self.assertFalse(set(entry.methods or ()) - declared)

    def test_subgroups_are_every_recorded_attribute(self):
        recorded = {
            "mimic3": ["sex", "race_ethnicity"],
            "mimic4": ["sex", "age_band", "race_ethnicity"], "eicu": ["sex", "age_band", "race_ethnicity"],
            "ptbxl": ["sex", "age_band"], "chestxray14": ["sex", "age_band"], "tuev": [], "covid19cxr": [], "nsrr_shhs": [], "mimic4_eicu": ["sex", "age_band", "race_ethnicity"], "chestxray14_mimic_cxr": [],
        }
        for name in NAMES:
            suite = load_suite(default_suite_path(name))
            for entry in suite.datasets:
                with self.subTest(suite=name, task=entry.task.path):
                    self.assertEqual(list(entry.subgroups), recorded[entry.name])
                    # the superclass task already puts sex on its samples
                    own = {"sex"} if entry.task.path.endswith(
                        ("PTBXLSuperclassClassification", "CrossSiteNextAdmissionMortality")
                    ) else set()
                    self.assertEqual(list(entry.attributes), [f for f in recorded[entry.name] if f not in own])
                    selected = [m for m in suite.methods if entry.methods is None or m.name in entry.methods]
                    keys = {m.params["group_key"] for m in selected if "group_key" in m.params}
                    # one group-conditional method per attribute, where the suite has them
                    has_them = any("group_key" in m.params for m in suite.methods)
                    self.assertEqual(keys, set(recorded[entry.name]) if has_them else set())
                    dropped = {m.name for m in suite.methods} - {m.name for m in selected}
                    self.assertTrue(all(n.startswith("group_conditional_") for n in dropped), dropped)

    def test_every_dataset_gets_two_models_with_the_same_stopping_rule(self):
        for name in NAMES:
            if name == "healthcp_generation":
                continue  # one generative model, and no tune split to stop on
            for entry in load_suite(default_suite_path(name)).datasets:
                with self.subTest(suite=name, task=entry.task.path):
                    self.assertEqual(len(entry.models), 2)
                    for model in entry.models:
                        training = {k: v for k, v in model.training.items() if k != "optimizer_params"}
                        self.assertEqual(training, {
                            "epochs": 50, "monitor": "loss", "monitor_criterion": "min", "patience": 5,
                        })


class TestEICUTask(unittest.TestCase):
    def test_eicu_uses_first_day_in_hospital_mortality(self):
        """Every eICU classification suite predicts first-day in-hospital mortality; the regression suite predicts the length of stay."""
        used = {
            name: entry.task.path
            for name in NAMES
            for entry in load_suite(default_suite_path(name)).datasets
            if entry.name == "eicu"
        }
        for name, task in used.items():
            expected = "pyhealth.tasks.LengthOfStayRegressioneICU" if name == "healthcp_regression_eicu" else "pyhealth.tasks.InHospitalMortality24hEICU"
            self.assertEqual(task, expected, name)


class TestFairTuning(unittest.TestCase):
    TUNABLE = {  # the setting each method with one is tuned over, in every suite
        "naive_raps": "raps_lambda", "naive_saps": "saps_lambda", "neighborhood": "lambda_L",
        "cluster": "n_clusters", "aci": "gamma", "aci_ordered": "gamma", "normalized": "floor",
    }

    def test_every_method_with_a_setting_gets_the_same_budget(self):
        for name in NAMES:
            for method in load_suite(default_suite_path(name)).methods:
                with self.subTest(suite=name, method=method.name):
                    if method.name in self.TUNABLE:
                        self.assertEqual(list(method.tune), [self.TUNABLE[method.name]])
                        self.assertEqual(len(method.tune[self.TUNABLE[method.name]]), 3)
                    else:
                        self.assertFalse(method.tune)

    def test_suites_that_tune_have_a_tune_split(self):
        for name in NAMES:
            suite = load_suite(default_suite_path(name))
            if any(m.tune for m in suite.methods):
                with self.subTest(suite=name):
                    ratios = suite.split.params.get("ratios", suite.split.ratios) if suite.split.params else suite.split.ratios
                    self.assertGreaterEqual(len(ratios), 3)


class TestExpansion(unittest.TestCase):
    def test_every_suite_expands(self):
        for name in NAMES:
            if "shift" in name:
                continue  # its split reads the dataset's shift groups
            with self.subTest(suite=name):
                suite = load_suite(default_suite_path(name))
                runs = expand(suite, dataset_blocks=blocks(suite))
                self.assertEqual(len({r.evaluation.id for r in runs}), len(runs))
                self.assertGreater(len(runs), 100)


if __name__ == "__main__":
    unittest.main()
