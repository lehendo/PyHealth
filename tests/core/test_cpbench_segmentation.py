"""Segmentation risk control through CPBench."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters.segmentation import (
    SEGMENTATION_METRICS,
    mask_metrics,
)
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.calib.predictionset import (
    ConformalMaskDilation,
    ConformalRiskControl,
    LearnThenTest,
)
from pyhealth.datasets import PatientSplit, SampleBuilder, create_sample_dataset
from pyhealth.models import BaseModel
from pyhealth.tasks import BaseTask


class Dataset:
    """Each image is a noisy copy of its mask; one column of the mask is padding."""

    def __init__(self, n=60, seed=0):
        rng = np.random.default_rng(seed)
        self.samples = []
        for i in range(n):
            mask = (rng.random((6, 7)) < 0.3).astype(np.float32)
            image = np.clip(rng.normal(0.3 + 0.3 * mask, 0.2), 0, 1).astype(np.float32)
            mask[:, -1] = 255
            self.samples.append(
                {"patient_id": f"p{i}", "image": image[None].tolist(), "mask": mask.tolist()}
            )

    def set_task(self, task, *, split, input_processors=None, output_processors=None):
        builder = SampleBuilder(
            task.input_schema, task.output_schema,
            input_processors=input_processors, output_processors=output_processors,
        )
        builder.fit(self.samples, split=split)
        return tuple(
            create_sample_dataset(
                [self.samples[int(i)] for i in rows], task.input_schema, task.output_schema,
                input_processors=builder.input_processors, output_processors=builder.output_processors,
            )
            for rows in builder.split_indices
        )


class Task(BaseTask):
    task_name = "synthetic_segmentation"
    input_schema = {"image": "tensor"}
    output_schema = {"mask": "tensor"}

    def __call__(self, sample):
        return [sample]


class PixelModel(BaseModel):
    """The probability map is the image itself."""

    mode = "segmentation_binary"

    def __init__(self, dataset):
        super().__init__(dataset)
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, image, mask=None, **kwargs):
        out = {"y_prob": image * self.scale, "logit": image}
        if mask is not None:
            out["y_true"] = mask
        return out


def evaluation(*, alpha=0.2, loss="fnr", options=None, metrics=SEGMENTATION_METRICS):
    return Evaluation({
        "dataset": {"class": Dataset, "params": {}},
        "task": {"class": Task, "params": {}},
        "model": {"class": PixelModel, "params": {}, "training": {"epochs": 0}},
        "method": {"class": ConformalRiskControl, "params": {"alpha": alpha, "loss": loss},
                   "options": {"segmentation": True, "calibration_kwargs": {}} if options is None else options},
        "metrics": list(metrics),
        "protocol": {
            "split": {"class": PatientSplit, "params": {"ratios": [0.2, 0.4, 0.4], "seed": 1}},
            "seed": 1, "batch_size": 4, "device": "cpu", "order": "dataset", "feedback": "none",
        },
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestMaskMetrics(unittest.TestCase):
    def test_by_hand(self):
        out = mask_metrics([4, 2, 0], [3, 4, 0], [2, 2, 0], [10, 8, 5], SEGMENTATION_METRICS)
        self.assertAlmostEqual(out["false_negative_rate"], (0.5 + 0 + 0) / 3)
        self.assertAlmostEqual(out["false_discovery_rate"], (1 / 3 + 0.5 + 0) / 3)
        self.assertAlmostEqual(out["miscoverage_overall_ps"], 1 / 3)
        self.assertAlmostEqual(out["empty_rate"], 1 / 3)
        self.assertAlmostEqual(out["set_size"], 7 / 3)
        self.assertAlmostEqual(out["predicted_fraction"], (0.3 + 0.5 + 0) / 3)
        with self.assertRaisesRegex(ValueError, "unknown segmentation metrics"):
            mask_metrics([1], [1], [1], [1], ["dice"])


class TestSegmentationAdapter(unittest.TestCase):
    def test_equals_risk_control_run_directly(self):
        item = evaluation()
        result = run(item)
        self.assertEqual(result.status, "success", result.metadata)
        with _seeded(1):
            _, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            method = ConformalRiskControl(model, alpha=0.2)
            method.calibrate(splits["calibration"])
            rows = []
            for i in range(len(splits["test"])):
                sample = splits["test"][i]
                truth = sample["mask"].numpy()
                mask = (sample["image"][0].double().numpy() >= float(method.t)) & (truth != 255)
                rows.append(((truth == 1).sum(), mask.sum(), (mask & (truth == 1)).sum(), (truth != 255).sum()))
        expected = mask_metrics(*np.array(rows).T, SEGMENTATION_METRICS)
        for name, value in expected.items():
            self.assertAlmostEqual(result.metrics[name], value, msg=name)
        self.assertEqual(result.metadata["threshold"], float(method.t))
        self.assertLess(result.metrics["false_negative_rate"], 0.3)
        self.assertGreater(result.metrics["false_negative_rate"], 0.1)
        self.assertNotIn("n_calibration", result.metadata)

    def test_cached_checkpoint_and_saved_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run(evaluation(), Path(directory))
            with patch.object(preparation, "train_model", side_effect=AssertionError("retrained")):
                second = run(evaluation(alpha=0.4), Path(directory))
            self.assertEqual(second.status, "success", second.metadata)
            self.assertGreater(second.metadata["threshold"], first.metadata["threshold"])
            with np.load(first.artifact) as saved:
                self.assertEqual(sorted(saved.files), ["found", "positives", "predicted", "valid"])
                self.assertEqual(len(saved["valid"]), 24)
                np.testing.assert_array_equal(saved["valid"], 36)
        self.assertAlmostEqual(run(evaluation()).metrics["set_size"], first.metrics["set_size"])

    def test_miscoverage_loss_records_split_sizes(self):
        result = run(evaluation(alpha=0.4, loss="miscoverage"))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual((result.metadata["n_calibration"], result.metadata["n_test"]), (24, 24))

    def test_bad_configuration(self):
        cases = (
            (evaluation(options={"segmentation": True, "extra": 1}), "unsupported method options"),
            (evaluation(metrics=["accuracy"]), "unknown segmentation metrics"),
            (evaluation(options={"calibration_kwargs": {}}), "multilabel"),
        )
        for item, message in cases:
            with self.subTest(message=message):
                result = run(item)
                self.assertEqual(result.status, "failed")
                self.assertIn(message, str(result.metadata))

    def test_mask_dilation(self):
        item = evaluation()
        params = dict(item.params)
        params["method"] = {"class": ConformalMaskDilation, "params": {"alpha": 0.2, "coverage": 0.9},
                            "options": {"segmentation": True, "calibration_kwargs": {}}}
        result = run(Evaluation(params))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metadata["coverage_metric"], "images_below_coverage")
        self.assertEqual((result.metadata["n_calibration"], result.metadata["n_test"]), (24, 24))
        with _seeded(1):
            _, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            method = ConformalMaskDilation(model, alpha=0.2, coverage=0.9)
            method.calibrate(splits["calibration"])
            below = []
            for i in range(len(splits["test"])):
                sample = splits["test"][i]
                truth = sample["mask"].numpy() == 1
                mask = method(image=sample["image"][None])["y_predset"][0].numpy()
                below.append((mask & truth).sum() < np.ceil(0.9 * truth.sum() - 1e-9))
        self.assertAlmostEqual(result.metrics["images_below_coverage"], np.mean(below))
        self.assertEqual(result.metadata["margin"], method.margin)

    def test_learn_then_test(self):
        for risk, name in (("fnr", "false_negative_rate"), ("fdr", "false_discovery_rate")):
            with self.subTest(risk=risk):
                params = dict(evaluation().params)
                params["method"] = {"class": LearnThenTest, "params": {"alpha": 0.4, "delta": 0.2, "risk": risk},
                                    "options": {"segmentation": True, "calibration_kwargs": {}}}
                result = run(Evaluation(params))
                self.assertEqual(result.status, "success", result.metadata)
                self.assertIn("certified", result.metadata)
                self.assertNotIn("n_calibration", result.metadata)
                if result.metadata["certified"]:
                    self.assertLess(result.metrics[name], 0.5)


if __name__ == "__main__":
    unittest.main()
