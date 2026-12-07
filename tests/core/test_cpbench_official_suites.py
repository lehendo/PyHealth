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
            "healthcp_ehr_classification", "healthcp_imaging_classification", "healthcp_multilabel",
            "healthcp_regression", "healthcp_shift_mimic4_temporal", "healthcp_signal_classification",
        ])

    def test_every_suite_follows_the_protocol_and_names_real_things(self):
        specs = load_specs()
        for name in NAMES:
            with self.subTest(suite=name):
                suite = load_suite(default_suite_path(name))
                self.assertEqual(suite.name, name)
                self.assertEqual(list(suite.seeds), [42, 43, 44, 45, 46])
                self.assertEqual(list(suite.alphas), [0.01, 0.05, 0.1, 0.2])
                self.assertEqual(suite.redraws.count, 20)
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

    def test_group_methods_only_where_samples_have_the_group(self):
        for name in NAMES:
            suite = load_suite(default_suite_path(name))
            for entry in suite.datasets:
                selected = [m for m in suite.methods if entry.methods is None or m.name in entry.methods]
                needs_group = [m.name for m in selected if m.name == "group_conditional" or "subgroup_key" in m.options]
                if needs_group:
                    with self.subTest(suite=name, task=entry.task.path):
                        self.assertIn("subgroup", entry.attributes, needs_group)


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
