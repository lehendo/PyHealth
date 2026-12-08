"""EnbPI through CPBench: a bootstrap ensemble trained once per seed."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.timing import method_timing
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.predictioninterval import EnbPI, bootstrap_indices
from pyhealth.datasets import PatientSplit, create_sample_dataset, get_dataloader
from pyhealth.models import MLP
from tests.core.test_cpbench_redraws import BLOCKS, document
from tests.core.test_cpbench_regression import Dataset, Task

METRICS = ["miscoverage_overall_ps", "interval_width", "mae"]


def evaluation(*, alpha=0.2, options=None, redraw=None, feedback="immediate"):
    protocol = {
        "split": {"class": PatientSplit, "params": {"ratios": [0.5, 0.25, 0.25], "seed": 2}},
        "seed": 2, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": feedback,
    }
    if redraw is not None:
        protocol["redraw"] = {"index": redraw, "calibration_fraction": 0.5}
        protocol["split"]["params"]["ratios"] = [0.5, 0.1, 0.4]
    return Evaluation({
        "dataset": {"class": Dataset, "params": {}},
        "task": {"class": Task, "params": {}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 2}},
        "method": {"class": EnbPI, "params": {"alpha": alpha},
                   "options": {"calibration_kwargs": {}, "ensemble": {"n_models": 4}} if options is None else options},
        "metrics": list(METRICS),
        "protocol": protocol,
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


def record_training():
    seen = []
    original = preparation.train_model

    def train(model, train_dataset, *args, **kwargs):
        seen.append([train_dataset[i]["patient_id"] for i in range(len(train_dataset))])
        return original(model, train_dataset, *args, **kwargs)

    return seen, patch.object(preparation, "train_model", train)


class TestEnbPIAdapter(unittest.TestCase):
    def test_members_train_on_their_bootstrap_samples(self):
        seen, patched = record_training()
        with patched:
            result = run(evaluation())
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(len(seen), 4)
        with _seeded(2):
            _, splits, _ = preparation.prepare_evaluation(evaluation(), required=("train",))
        ids = [splits["train"][i]["patient_id"] for i in range(len(splits["train"]))]
        rows = bootstrap_indices(len(ids), 4, 1, 2)
        self.assertEqual(seen, [[ids[i] for i in row] for row in rows])
        self.assertEqual((result.metadata["n_models"], result.metadata["n_train"]), (4, len(ids)))

    def test_a_held_bootstrap_sample_is_the_rows_of_the_split(self):
        with tempfile.TemporaryDirectory() as directory:
            built = create_sample_dataset(
                [{"patient_id": f"p{i}", "x": [float(i), 1.0], "label": float(i)} for i in range(12)],
                {"x": "tensor"}, {"label": "regression"}, in_memory=False,
                dataset_name=directory,
            )
            # a training pass leaves the split shuffling: the rows must not follow it
            list(get_dataloader(built, 4, shuffle=True, seed=3))
            rows = [7, 0, 7, 11, 3]
            held = preparation._HeldRows(built, rows)
            read = built._held_samples
            other = preparation._HeldRows(built, [1, 2])
            self.assertIs(built._held_samples, read)  # read once, shared
            built.set_shuffle(False)
            plain = [built[i] for i in range(len(built))]
            self.assertEqual(len(held), 5)
            for sample, row in zip(held, rows):
                self.assertEqual(sample["patient_id"], plain[row]["patient_id"])
                self.assertTrue(torch.equal(sample["x"], plain[row]["x"]))
                self.assertTrue(torch.equal(sample["label"], plain[row]["label"]))
            self.assertEqual(held.patient_to_index, {"p7": [0, 2], "p0": [1], "p11": [3], "p3": [4]})
            self.assertEqual([s["patient_id"] for s in other], ["p1", "p2"])
            batch = next(iter(get_dataloader(held, 5, shuffle=True, seed=1)))
            self.assertEqual(sorted(batch["patient_id"]), sorted(f"p{r}" for r in rows))
            model = MLP(held, embedding_dim=4, hidden_dim=4)
            self.assertEqual(model(**batch)["y_prob"].shape[0], 5)

    def test_equals_the_method_run_directly(self):
        with tempfile.TemporaryDirectory() as directory:
            for stream in (True, False):
                with self.subTest(stream_calibration=stream):
                    item = evaluation(options={"calibration_kwargs": {}, "ensemble": {"n_models": 4},
                                               "stream_calibration": stream})
                    result = run(item, Path(directory))
                    self.assertEqual(result.status, "success", result.metadata)
                    with _seeded(2):
                        params = dict(item.params)
                        params["protocol"] = {**params["protocol"], "bootstrap": {"index": 0, "n_models": 4, "block_size": 1}}
                        _, splits, first = preparation.prepare_evaluation(
                            Evaluation(params), required=("train", "calibration", "test"), cache_dir=Path(directory))
                        models = [first]
                        for b in range(1, 4):
                            params["protocol"] = {**params["protocol"], "bootstrap": {"index": b, "n_models": 4, "block_size": 1}}
                            models.append(preparation.prepare_bootstrap_model(dict(params), splits, Path(directory)))
                        method = EnbPI(models, bootstrap_indices(len(splits["train"]), 4, 1, 2), alpha=0.2)
                        method.fit(splits["train"])
                        if stream:
                            method.calibrate(splits["calibration"])
                        batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
                        out = method(x=batch["x"], label=batch["label"])
                    processor = first.dataset.output_processors["label"]
                    bounds = out["y_interval"].numpy() * processor.scale + processor.center
                    truth = batch["label"].numpy().reshape(-1) * processor.scale + processor.center
                    self.assertAlmostEqual(result.metrics["interval_width"], float(np.mean(bounds[:, 1] - bounds[:, 0])), places=3)
                    self.assertAlmostEqual(result.metrics["miscoverage_overall_ps"],
                                           float(np.mean((truth < bounds[:, 0]) | (truth > bounds[:, 1]))))
                    self.assertGreater(result.metrics["interval_width"], 10)  # original units
                    self.assertEqual(result.metadata["n_streamed_calibration"], len(splits["calibration"]) if stream else 0)
                    self.assertTrue(Path(result.artifact).exists())

    def test_the_ensemble_is_trained_once_for_all_redraws_and_alphas(self):
        seen, patched = record_training()
        with tempfile.TemporaryDirectory() as directory, patched:
            results = [run(evaluation(redraw=draw, alpha=alpha), Path(directory))
                       for draw in (0, 1) for alpha in (0.2, 0.3)]
        self.assertEqual([r.status for r in results], ["success"] * 4, [r.metadata for r in results])
        self.assertEqual(len(seen), 4)
        self.assertNotEqual(results[0].metrics["interval_width"], results[2].metrics["interval_width"])
        self.assertEqual(len({str(r.artifact) for r in results}), 4)

    def test_the_ensemble_is_fitted_once_and_every_run_is_charged_for_it(self):
        calls, original = [], EnbPI.fit

        def fit(self, train_dataset):
            calls.append(1)
            return original(self, train_dataset)

        with tempfile.TemporaryDirectory() as directory, patch.object(EnbPI, "fit", fit):
            root = Path(directory)
            for draw, alpha in ((0, 0.2), (0, 0.3), (1, 0.2)):
                self.assertEqual(run(evaluation(redraw=draw, alpha=alpha), root).status, "success")
            self.assertEqual(len(calls), 1)

            saved = next((root / "cpbench" / "helpers").glob("*/*.pkl"))
            with open(saved, "rb") as file:
                state, spent = pickle.load(file)
            with open(saved, "wb") as file:  # make the recorded time easy to see
                pickle.dump((state, spent + 1000.0), file)
            with method_timing(EnbPI) as seconds:
                self.assertEqual(run(evaluation(redraw=1, alpha=0.3), root).status, "success")
            self.assertGreater(seconds["calibration_seconds"], 1000.0)
            self.assertEqual(len(calls), 1)

            # another member than the first with other weights: the saved fit is not its
            for checkpoint in sorted((root / "cpbench" / "checkpoints").glob("*/model.ckpt")):
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                before = checkpoint.read_bytes()
                torch.save({k: v + 0.5 if v.is_floating_point() else v for k, v in loaded.items()}, checkpoint)
                self.assertEqual(run(evaluation(redraw=2), root).status, "success")
                self.assertEqual(len(calls), 2, checkpoint)
                calls.pop()
                checkpoint.write_bytes(before)
                for other in (root / "cpbench" / "helpers").glob("*/*.pkl"):
                    if other != saved:
                        other.unlink()

    def test_bad_configuration_fails_before_training(self):
        cases = (
            (evaluation(options={"extra": 1}), "unsupported method options"),
            (evaluation(options={"ensemble": {"size": 3}}), "unknown ensemble"),
            (evaluation(options={"calibration_kwargs": {"x": 1}}), "calibration_kwargs"),
            (evaluation(feedback="none"), "feedback"),
        )
        for item, message in cases:
            with self.subTest(message=message), patch.object(preparation, "train_model", side_effect=AssertionError("trained")):
                result = run(item)
            self.assertEqual(result.status, "failed")
            self.assertIn(message, str(result.metadata))

    def test_block_size_reaches_the_samples(self):
        seen, patched = record_training()
        with patched:
            result = run(evaluation(options={"ensemble": {"n_models": 3, "block_size": 25}}))
        self.assertEqual(result.status, "success", result.metadata)
        first = seen[0]
        with _seeded(2):
            _, splits, _ = preparation.prepare_evaluation(evaluation(), required=("train",))
        ids = [splits["train"][i]["patient_id"] for i in range(len(splits["train"]))]
        start = ids.index(first[0])
        self.assertEqual(first[:25], ids[start:start + 25])


class TestGrid(unittest.TestCase):
    def test_suites_give_enbpi_feedback(self):
        spec = parse_suite(document(
            redraws=None, split={"ratios": [0.4, 0.4, 0.2]},
            methods=[{"name": "enbpi", "class": "pyhealth.calib.predictioninterval.EnbPI",
                      "options": {"ensemble": {"n_models": 5}}}],
        ))
        item = expand(spec, dataset_blocks=BLOCKS)[0].evaluation
        self.assertEqual(item.params["protocol"]["feedback"], "immediate")
        self.assertEqual(item.params["method"]["options"]["ensemble"], {"n_models": 5})


if __name__ == "__main__":
    unittest.main()
