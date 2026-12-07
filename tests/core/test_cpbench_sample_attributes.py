"""Patient record fields on samples, for subgroup evaluation."""

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared.sample_attributes import WithSampleAttributes
from pyhealth.datasets import MIMIC3Dataset
from pyhealth.tasks import BaseTask
from tests.core.test_cpbench_protocol import DEMO, document


class Visits(BaseTask):
    task_name = "visits"
    input_schema = {"x": "tensor"}
    output_schema = {"label": "binary"}

    def __init__(self, copies=2):
        super().__init__()
        self.copies = copies

    def __call__(self, patient):
        return [{"patient_id": patient.patient_id, "x": [1.0], "label": 0} for _ in range(self.copies)]


class FakePatient:
    patient_id = "7"

    def __init__(self, tables):
        self.tables = tables

    def get_events(self, event_type):
        return [SimpleNamespace(attr_dict=row) for row in self.tables.get(event_type, [])]


class TestWrapper(unittest.TestCase):
    def test_adds_the_first_record_value_to_every_sample(self):
        task = WithSampleAttributes(Visits(), {"sex": "patients.gender", "age": "patients.age", "race": "admissions.race"})
        patient = FakePatient({"patients": [{"gender": "F", "age": 61}], "admissions": [{"race": "A"}, {"race": "B"}]})
        samples = task(patient)
        self.assertEqual(len(samples), 2)
        for sample in samples:
            self.assertEqual((sample["sex"], sample["age"], sample["race"], sample["x"]), ("F", "61", "A", [1.0]))

    def test_missing_values_are_unknown(self):
        task = WithSampleAttributes(Visits(1), {"a": "patients.gender", "b": "patients.none", "c": "other.x"})
        sample = task(FakePatient({"patients": [{"gender": ""}]}))[0]
        self.assertEqual((sample["a"], sample["b"], sample["c"]), ("unknown",) * 3)
        self.assertEqual(WithSampleAttributes(Visits(0), {"a": "patients.gender"})(FakePatient({})), [])

    def test_cache_name_is_stable_and_follows_the_arguments(self):
        def name(task):
            return MIMIC3Dataset._task_cache_dir(SimpleNamespace(cache_dir=Path("/c")), task).name

        make = lambda copies=2, source="patients.gender": WithSampleAttributes(Visits(copies), {"s": source})
        self.assertEqual(name(make()), name(make()))
        self.assertNotEqual(name(make()), name(Visits()))
        self.assertNotEqual(name(make()), name(make(copies=3)))
        self.assertNotEqual(name(make()), name(make(source="patients.age")))
        self.assertTrue(name(make()).startswith("visits_"))

    def test_survives_pickling(self):
        task = pickle.loads(pickle.dumps(WithSampleAttributes(Visits(1), {"sex": "patients.gender"})))
        self.assertEqual(task(FakePatient({"patients": [{"gender": "M"}]}))[0]["sex"], "M")

    def test_bad_attributes(self):
        for attributes, message in (
            ({}, "at least one"), ({"s": "gender"}, "table.column"), ({"s": "a.b.c"}, "table.column"),
            ({"s": ".gender"}, "table.column"), ({"x": "patients.gender"}, "already used"),
            ({"label": "patients.gender"}, "already used"), ({"patient_id": "patients.gender"}, "already used"),
        ):
            with self.subTest(attributes=attributes), self.assertRaisesRegex(ValueError, message):
                WithSampleAttributes(Visits(), attributes)

        class Clash(Visits):
            def __call__(self, patient):
                return [{**s, "sex": "?"} for s in super().__call__(patient)]

        with self.assertRaisesRegex(ValueError, "already have"):
            WithSampleAttributes(Clash(1), {"sex": "patients.gender"})(FakePatient({}))


class TestSuite(unittest.TestCase):
    def suite(self, attributes):
        task = {"class": "pyhealth.tasks.MortalityPredictionMIMIC3"}
        if attributes:
            task["attributes"] = attributes
        return parse_suite(document(
            seeds=[1], alphas=[0.3], metrics=["accuracy", "miscoverage_overall_ps", "set_size"],
            split={"ratios": [0.4, 0.3, 0.3]},
            methods=[{"name": "group", "class": "pyhealth.calib.predictionset.GroupConditionalConformal"}],
            datasets=[{"name": "mimic3", "task": task, "models": [
                {"name": "rnn", "class": "pyhealth.models.RNN",
                 "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 1}}]}],
        ))

    def test_attributes_reach_the_evaluation(self):
        roots = {"mimic3": DEMO / "mimic3demo"}
        plain = expand(self.suite(None), roots=roots)[0].evaluation
        with_field = expand(self.suite({"subgroup": "patients.gender"}), roots=roots)[0].evaluation
        self.assertNotIn("attributes", plain.params["task"])
        self.assertEqual(with_field.params["task"]["attributes"], {"subgroup": "patients.gender"})
        self.assertNotEqual(plain.id, with_field.id)

    def test_attributes_must_be_a_mapping(self):
        with self.assertRaisesRegex(ValueError, "attributes"):
            self.suite(["patients.gender"])

    def test_an_evaluation_with_a_list_of_attributes_fails(self):
        item = expand(self.suite({"subgroup": "patients.gender"}), roots={"mimic3": DEMO / "mimic3demo"})[0].evaluation
        params = dict(item.params)
        params["task"] = {**params["task"], "attributes": ["patients.gender"]}
        with self.assertRaisesRegex(TypeError, "task.attributes"):
            CPBench().evaluate([Evaluation(params)])

    def test_group_conditional_runs_on_a_record_field(self):
        item = expand(self.suite({"subgroup": "patients.gender"}), roots={"mimic3": DEMO / "mimic3demo"})[0].evaluation
        with tempfile.TemporaryDirectory() as directory:
            result = CPBench().evaluate([item], cache_dir=Path(directory))[item]
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sorted(result.metadata["group_thresholds"]), ["F", "M"])
        self.assertEqual(result.metadata["group_key"], "subgroup")


if __name__ == "__main__":
    unittest.main()
