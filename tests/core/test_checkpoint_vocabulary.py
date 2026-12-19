"""A reloaded model reads its own vocabulary, also when the dataset cache was rebuilt."""

import unittest

from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import load_splits
from pyhealth.datasets import BaseDataset, PatientSplit, create_sample_dataset


def _samples(codes):
    return [
        {"patient_id": f"p{i}", "visit_id": f"v{i}", "conditions": list(codes), "label": float(i)}
        for i in range(12)
    ]


def _build(codes):
    return create_sample_dataset(
        _samples(codes), _Task.input_schema, _Task.output_schema, in_memory=True)


class _Task:
    input_schema = {"conditions": "sequence"}
    output_schema = {"label": "regression"}


class _Dataset(BaseDataset):
    """Its native cache holds the codes in ``cached`` order."""

    cached, calls = ("a", "b"), []

    def __init__(self, cache_dir=None, **kwargs):
        self.cache_dir = cache_dir

    def set_task(self, task, split=None, **processors):
        _Dataset.calls.append(processors)
        return tuple(_build(_Dataset.cached) for _ in range(3))


class TestCheckpointVocabulary(unittest.TestCase):
    def _reload(self, cached):
        fitted = _build(("a", "b"))
        schema = type("Schema", (), {
            "input_schema": _Task.input_schema, "output_schema": _Task.output_schema,
            "input_processors": fitted.input_processors,
            "output_processors": fitted.output_processors})()
        _Dataset.cached, _Dataset.calls = cached, []
        load_splits(
            {"class": _Dataset, "params": {}}, {"class": _Task},
            {"class": PatientSplit, "params": {"ratios": [0.5, 0.25, 0.25], "seed": 0}},
            schema=schema, cache_dir="/tmp/unused")
        return fitted, _Dataset.calls

    def test_a_cache_with_the_same_vocabulary_is_reused(self):
        _, calls = self._reload(("a", "b"))
        self.assertEqual(calls, [{}])

    def test_a_cache_with_other_indices_uses_the_saved_processors(self):
        fitted, calls = self._reload(("b", "a"))
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1]["input_processors"], fitted.input_processors)


if __name__ == "__main__":
    unittest.main()
