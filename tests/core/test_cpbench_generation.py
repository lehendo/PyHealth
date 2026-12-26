"""Conformal language modeling of next-visit generation through CPBench."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import generation
from pyhealth.benchmarks.cpbench.adapters.generation import (
    GENERATION_METRICS,
    make_record,
)
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.generation import (
    ConformalLanguageModeling,
    length_normalized_quality,
)
from pyhealth.datasets import PatientSplit, SampleBuilder, create_sample_dataset
from pyhealth.models import MLP
from pyhealth.models.generators.gpt2 import GPT2
from pyhealth.tasks import BaseTask
from tests.core.test_cpbench_redraws import BLOCKS, document

METRICS = list(GENERATION_METRICS)


class Dataset:
    """Each patient repeats one of four fixed visits, so the next visit is learnable."""

    def __init__(self, n=160, seed=0):
        rng = np.random.default_rng(seed)
        kinds = [["A10", "B20"], ["C30"], ["D40", "E50"], ["F60", "G70"]]
        self.samples = []
        for i in range(n):
            kind = int(rng.integers(0, 4))
            self.samples.append(
                {"patient_id": f"p{i}", "visits": [kinds[kind]] * 3, "group": f"g{i % 3}"}
            )

    def set_task(self, task, *, split, input_processors=None, output_processors=None):
        builder = SampleBuilder(task.input_schema, task.output_schema,
                                input_processors=input_processors, output_processors=output_processors)
        builder.fit(self.samples, split=split)
        return tuple(
            create_sample_dataset([self.samples[int(i)] for i in rows], task.input_schema, task.output_schema,
                                  input_processors=builder.input_processors,
                                  output_processors=builder.output_processors)
            for rows in builder.split_indices
        )


class Task(BaseTask):
    task_name = "synthetic_visits"
    input_schema = {"visits": "nested_sequence"}
    output_schema = {}

    def __call__(self, sample):
        return [sample]


def evaluation(*, alpha=0.2, options=None, redraw=None, metrics=METRICS, model=None, epochs=12):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": [0.5, 0.25, 0.25], "seed": 2}},
        "seed": 2, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": "none",
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
        protocol["split"]["params"]["ratios"] = [0.5, 0.1, 0.4]
    return Evaluation({
        "dataset": {"class": Dataset, "params": {}},
        "task": {"class": Task, "params": {}},
        "model": model or {"class": GPT2, "params": {"embed_dim": 32, "n_heads": 2, "n_layers": 2, "max_len": 32},
                           "training": {"epochs": epochs, "optimizer_params": {"lr": 0.01}}},
        "method": {"class": ConformalLanguageModeling, "params": {"alpha": alpha},
                   "options": {"calibration_kwargs": {}, "sampling": {"num_samples": 8, "max_new_tokens": 6},
                               "judge": {"threshold": 0.5}} if options is None else options},
        "metrics": list(metrics),
        "protocol": protocol,
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestRecord(unittest.TestCase):
    def test_judged_on_code_categories(self):
        generated = {"candidates": [["I109", "E119"], ["I10"], []], "log_probs": [-1.0, -2.0, -3.0],
                     "lengths": [3, 2, 1], "reference": ["I109", "E11"]}
        record = make_record(generated, 1.0, 3)
        self.assertEqual(record.admissible.tolist(), [True, False, False])
        self.assertEqual(record.similarity[0][1], 0.5)
        self.assertEqual(make_record(generated, 0.5, 3).admissible.tolist(), [True, True, False])
        # whole codes: "I109" matches half of the visit, "I10" and "E119" do not
        self.assertEqual(make_record(generated, 0.3, 0).admissible.tolist(), [True, False, False])
        self.assertAlmostEqual(record.quality[1], length_normalized_quality(-2.0, 2))


class TestAdapter(unittest.TestCase):
    def test_learns_covers_and_reports(self):
        result = run(evaluation())
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(sorted(result.metrics), sorted(METRICS))
        self.assertGreater(result.metrics["any_admissible_rate"], 0.9)
        self.assertEqual(result.metrics["abstention_rate"], 0.0)
        self.assertLess(result.metrics["miscoverage_overall_ps"], 0.25)
        self.assertLess(result.metrics["set_size"], 8)
        self.assertEqual((result.metadata["n_calibration_patients"], result.metadata["n_test"]), (40, 40))
        self.assertNotIn("n_calibration", result.metadata)  # no split conformal reference

    def test_metrics_equal_the_method_run_over_the_cached_samples(self):
        # an undertrained model: some patients have no admissible sample
        item = evaluation(alpha=0.6, epochs=2, options={
            "sampling": {"num_samples": 6, "max_new_tokens": 6}, "judge": {"threshold": 0.5}})
        with tempfile.TemporaryDirectory() as directory:
            result = run(item, Path(directory))
            self.assertEqual(result.status, "success", result.metadata)
            (stored,) = (Path(directory) / "cpbench/predictions/generation").glob("*.json")
            store = json.loads(stored.read_text())
        _, splits, _ = preparation.prepare_evaluation(item, required=("calibration", "test"))
        ids = {role: [splits[role][i]["patient_id"] for i in range(len(splits[role]))] for role in ("calibration", "test")}
        method = ConformalLanguageModeling(alpha=0.6)
        method.calibrate([make_record(store[p], 0.5, 3) for p in ids["calibration"]])
        records = [make_record(store[p], 0.5, 3) for p in ids["test"]]
        outputs = [method.predict(r) for r in records]
        expected = {
            "miscoverage_overall_ps": np.mean([not r.admissible[o["indices"]].any() for r, o in zip(records, outputs)]),
            "set_size": np.mean([len(o["indices"]) for o in outputs]),
            "samples_drawn": np.mean([o["drawn"] for o in outputs]),
            "abstention_rate": float(method.abstained),
            "any_admissible_rate": np.mean([r.admissible.any() for r in records]),
        }
        for name, value in expected.items():
            self.assertAlmostEqual(result.metrics[name], float(value), msg=name)
        # the case is informative: the numbers the mutations confuse are different
        self.assertFalse(method.abstained)
        self.assertLess(expected["any_admissible_rate"], 1.0)
        self.assertNotAlmostEqual(expected["samples_drawn"], expected["set_size"])
        self.assertNotAlmostEqual(expected["miscoverage_overall_ps"], 1 - expected["any_admissible_rate"])

    def test_each_patient_is_sampled_once_per_model(self):
        calls = []
        original = GPT2.sample_next_visit

        def record(self, visits, **kwargs):
            calls.append(kwargs["seed"])
            return original(self, visits, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.object(GPT2, "sample_next_visit", record):
            results = [run(evaluation(redraw=draw, alpha=alpha, epochs=2), Path(directory))
                       for draw in (0, 1) for alpha in (0.2, 0.4)]
            self.assertEqual([r.status for r in results], ["success"] * 4, [r.metadata for r in results])
            self.assertEqual(len(calls), 64)  # the held-out pool, once
            self.assertEqual(len(set(calls)), 64)  # a seed per patient
            with np.load(results[0].artifact) as saved:
                self.assertEqual(len(saved["missed"]), results[0].metadata["n_test"])
                self.assertAlmostEqual(float(saved["missed"].mean()), results[0].metrics["miscoverage_overall_ps"])
            again = run(evaluation(redraw=0, alpha=0.2, epochs=2), Path(directory))
        self.assertEqual(len(calls), 64)
        self.assertEqual(again.metrics, results[0].metrics)

    def test_an_interrupted_run_keeps_what_it_sampled(self):
        original = GPT2.sample_next_visit
        calls = []

        def fail_at_40(self, visits, **kwargs):
            if len(calls) == 39:
                raise RuntimeError("interrupted")
            calls.append(kwargs["seed"])
            return original(self, visits, **kwargs)

        def count(self, visits, **kwargs):
            calls.append(kwargs["seed"])
            return original(self, visits, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.object(generation, "SAVE_EVERY", 16):
            with patch.object(GPT2, "sample_next_visit", fail_at_40):
                self.assertEqual(run(evaluation(epochs=3), Path(directory)).status, "failed")
            (stored,) = (Path(directory) / "cpbench/predictions/generation").glob("*.json")
            self.assertEqual(len(json.loads(stored.read_text())), 32)
            calls.clear()
            with patch.object(GPT2, "sample_next_visit", count):
                resumed = run(evaluation(epochs=3), Path(directory))
            self.assertEqual(resumed.status, "success", resumed.metadata)
            self.assertEqual(len(calls), 80 - 32)
        self.assertEqual(resumed.metrics, run(evaluation(epochs=3)).metrics)

    def test_cached_and_uncached_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = run(evaluation(epochs=3), Path(directory))
        self.assertEqual(run(evaluation(epochs=3)).metrics, cached.metrics)

    def test_an_impossible_target_is_reported_as_abstention(self):
        result = run(evaluation(options={"sampling": {"num_samples": 2, "max_new_tokens": 6},
                                         "judge": {"threshold": 0.5}}, alpha=0.01, epochs=0))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metrics["abstention_rate"], 1.0)
        self.assertEqual((result.metrics["set_size"], result.metrics["samples_drawn"]), (2.0, 2.0))
        self.assertTrue(result.metadata["abstained"])
        self.assertIsNone(result.metadata["thresholds"])

    def test_bad_configuration(self):
        mlp = {"class": MLP, "params": {}, "training": {"epochs": 0}}
        cases = (
            (evaluation(options={"extra": 1}), "unsupported method options"),
            (evaluation(options={"sampling": {"beam": 2}}), "unknown sampling"),
            (evaluation(options={"judge": {"metric": "x"}}), "unknown judge"),
            (evaluation(options={"calibration_kwargs": {"a": 1}}), "calibration_kwargs"),
            (evaluation(metrics=["accuracy"]), "unknown generation metrics"),
        )
        for item, message in cases:
            with self.subTest(message=message), patch.object(preparation, "train_model", side_effect=AssertionError("trained")):
                result = run(item)
            self.assertEqual(result.status, "failed")
            self.assertIn(message, str(result.metadata))


class TestGrid(unittest.TestCase):
    def test_suites_sweep_alpha(self):
        spec = parse_suite(document(
            redraws=None, alphas=[0.1, 0.2], metrics=["set_size"], split={"ratios": [0.4, 0.4, 0.2]},
            methods=[{"name": "clm", "class": "pyhealth.calib.generation.ConformalLanguageModeling",
                      "params": {"score": "sum"}}],
        ))
        runs = expand(spec, dataset_blocks=BLOCKS)
        self.assertEqual([r.evaluation.params["method"]["params"]["alpha"] for r in runs if r.seed == runs[0].seed], [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
