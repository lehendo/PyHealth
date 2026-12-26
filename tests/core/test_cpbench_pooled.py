"""Pooled datasets in the registry, holding out a site, and grouping sample fields."""

import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench.protocol.manifest import (
    dataset_fingerprints,
    portable_id,
)
from pyhealth.benchmarks.cpbench.protocol.spec import default_suite_path, load_suite
from pyhealth.benchmarks.cpbench.registry import check_roots, get_spec, load_specs
from pyhealth.benchmarks.cpbench.registry.datasets import dataset_block
from pyhealth.benchmarks.cpbench.scenarios import SiteSplit
from pyhealth.benchmarks.cpbench.shared.sample_attributes import WithSampleAttributes
from pyhealth.datasets import PooledDataset
from tests.core.test_cpbench_sample_attributes import FakePatient, Visits

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core"
ROOTS = {"mimic4": DEMO / "mimic4demo", "eicu": DEMO / "eicudemo"}


class TestPooled(unittest.TestCase):
    def test_each_member_is_found_as_its_own_entry(self):
        block = dataset_block("mimic4_eicu", profile="full", roots=ROOTS)
        self.assertIs(block["class"], PooledDataset)
        sources = block["params"]["sources"]
        self.assertEqual(
            {site: (s["dataset"], s["root"]) for site, s in sources.items()},
            {"mimic4": ("MIMIC4EHRDataset", str(ROOTS["mimic4"])), "eicu": ("eICUDataset", str(ROOTS["eicu"]))},
        )
        self.assertEqual(sources["mimic4"]["tables"], ["patients", "admissions", "diagnoses_icd"])
        self.assertFalse(block["params"]["dev"])
        self.assertTrue(dataset_block("mimic4_eicu", roots=ROOTS)["params"]["dev"])
        ok, detail = check_roots(("mimic4_eicu",), ROOTS)["mimic4_eicu"]
        self.assertTrue(ok, detail)
        self.assertIn(str(ROOTS["eicu"]), detail)
        with tempfile.TemporaryDirectory() as empty:
            ok, _ = check_roots(("mimic4_eicu",), {**ROOTS, "eicu": empty})["mimic4_eicu"]
        self.assertFalse(ok)

    def test_identity_ignores_where_the_members_live(self):
        def item(root):
            return Evaluation({"dataset": {"class": PooledDataset, "params": {
                "sources": {"a": {"dataset": "eICUDataset", "root": root, "tables": []}}}}})

        self.assertEqual(portable_id(item("/x")), portable_id(item("/y")))
        self.assertNotEqual(item("/x").id, item("/y").id)

    def test_manifest_describes_every_member(self):
        suite = load_suite(default_suite_path("healthcp_shift_mimic4_to_eicu"))
        found = dataset_fingerprints(suite, ROOTS)["mimic4_eicu"]
        self.assertEqual(sorted(found), ["eicu", "mimic4"])
        self.assertTrue(found["eicu"]["marker_files"])

    def test_bad_entries(self):
        member = "{dataset: X, tables: [a]}"
        for text in (
            f"{{dataset_class: P, modality: ehr, pooled: {{a: {member}}}}}",
            f"{{dataset_class: P, modality: ehr, pooled: {{a: {member}, b: {{dataset: X}}}}}}",
            f"{{dataset_class: P, modality: ehr, root_marker: x, pooled: {{a: {member}, b: {member}}}}}",
            f"{{modality: ehr, pooled: {{a: {member}, b: {member}}}}}",
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "d.yaml"
                path.write_text(textwrap.dedent(f"datasets:\n  demo: {text}\n"))
                with self.assertRaises(ValueError):
                    load_specs(path)
        self.assertFalse(get_spec("eicu").pooled)


class TestSiteSplit(unittest.TestCase):
    def setUp(self):
        self.index = {f"a:{i}": [2 * i, 2 * i + 1] for i in range(40)}
        self.index.update({f"b:{i}": [80 + i] for i in range(10)})

    def test_the_held_out_site_is_the_test_part(self):
        parts = SiteSplit(["b"], ratios=[0.5, 0.25, 0.25], seed=1).split_indices(self.index)
        self.assertEqual([len(p) for p in parts], [40, 20, 20, 10])
        self.assertEqual(parts[-1].tolist(), list(range(80, 90)))
        self.assertEqual(sorted(np.concatenate(parts).tolist()), list(range(90)))
        again = SiteSplit(["b"], ratios=[0.5, 0.25, 0.25], seed=1).split_indices(self.index)
        other = SiteSplit(["b"], ratios=[0.5, 0.25, 0.25], seed=2).split_indices(self.index)
        self.assertEqual(parts[0].tolist(), again[0].tolist())
        self.assertNotEqual(parts[0].tolist(), other[0].tolist())

    def test_identity_and_errors(self):
        split = SiteSplit(["b"], seed=3)
        self.assertEqual(split.to_dict(), {"kind": "site", "test_sites": ["b"], "ratios": [0.75, 0.25], "seed": 3})
        with self.assertRaisesRegex(ValueError, "not sites"):
            SiteSplit(["c"]).split_indices(self.index)
        for arguments in (([],), (["b"], [0.5, 0.6])):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                SiteSplit(*arguments)


class TestSampleFields(unittest.TestCase):
    def test_a_sample_field_can_be_grouped(self):
        class Aged(Visits):
            def __call__(self, patient):
                return [{**s, "years": 30 + 40 * i} for i, s in enumerate(super().__call__(patient))]

        task = WithSampleAttributes(Aged(2), {"band": {"from": "sample.years", "bins": [45, 65]}})
        self.assertEqual([s["band"] for s in task(FakePatient({}))], ["<45", "65+"])
        task = WithSampleAttributes(Aged(2), {"years": "sample.years"})
        with self.assertRaisesRegex(ValueError, "already have"):
            task(FakePatient({}))


if __name__ == "__main__":
    unittest.main()


class TestPooledMemberTables(unittest.TestCase):
    """A member that fixes its own tables must not be handed any."""

    def test_empty_tables_are_not_forwarded(self):
        import pyhealth.datasets as datasets

        seen = {}

        class Fixed(datasets.BaseDataset):
            def __init__(self, root, cache_dir=None, dev=False, num_workers=1, **kwargs):
                seen["fixed"] = kwargs

        class Chosen(datasets.BaseDataset):
            def __init__(self, root, tables, cache_dir=None, dev=False, num_workers=1, **kwargs):
                seen["chosen"] = tables

        datasets._FixedSite, datasets._ChosenSite = Fixed, Chosen
        try:
            with tempfile.TemporaryDirectory() as cache:
                try:
                    PooledDataset(
                        {"a": {"dataset": "_FixedSite", "root": "/x", "tables": []},
                         "b": {"dataset": "_ChosenSite", "root": "/y", "tables": ["t1"]}},
                        cache_dir=cache,
                    )
                except Exception:
                    pass  # the fakes have no events; only the arguments they got matter
        finally:
            del datasets._FixedSite, datasets._ChosenSite
        self.assertEqual(seen.get("fixed"), {})
        self.assertEqual(seen.get("chosen"), ["t1"])

    def test_the_chest_xray_pair_is_registered(self):
        spec = get_spec("chestxray14_mimic_cxr", load_specs())
        self.assertEqual(sorted(spec.pooled), ["chestxray14", "mimic_cxr"])
        self.assertEqual(spec.pooled["chestxray14"]["tables"], ())
        self.assertEqual(spec.pooled["mimic_cxr"]["tables"], ("metadata", "chexpert"))

