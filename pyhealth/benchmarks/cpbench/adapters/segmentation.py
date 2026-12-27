"""Segmentation evaluation of risk-controlled foreground masks."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.predictionset.crc import SEGMENTATION_MODES, _foreground
from pyhealth.datasets import get_dataloader

SEGMENTATION_METRICS = (
    "false_negative_rate",
    "false_discovery_rate",
    "miscoverage_overall_ps",
    "empty_rate",
    "set_size",
    "predicted_fraction",
)


def mask_metrics(positives, predicted, found, valid, names):
    """Metrics from per-image pixel counts, each averaged over images.

    ``positives`` counts true foreground pixels, ``predicted`` the pixels of the
    predicted mask, ``found`` those that are both, ``valid`` all pixels that are not
    ignored. ``false_negative_rate`` (0 for an image without foreground) is the loss
    risk control bounds; ``false_discovery_rate`` is 0 for an empty mask;
    ``miscoverage_overall_ps`` is the share of images with any foreground missed;
    ``set_size`` is the mean number of predicted pixels.

    Examples:
        >>> out = mask_metrics([4, 0], [2, 0], [2, 0], [8, 8],
        ...                    ["false_negative_rate", "empty_rate", "predicted_fraction"])
        >>> out["false_negative_rate"], out["empty_rate"], out["predicted_fraction"]
        (0.25, 0.5, 0.125)
    """
    unknown = set(names) - set(SEGMENTATION_METRICS)
    if unknown:
        raise ValueError(
            f"unknown segmentation metrics: {sorted(unknown)}; choose from {SEGMENTATION_METRICS}"
        )
    positives, predicted, found, valid = (
        np.asarray(a, dtype=float) for a in (positives, predicted, found, valid)
    )
    values = {
        "false_negative_rate": lambda: np.mean((positives - found) / np.maximum(positives, 1)),
        "false_discovery_rate": lambda: np.mean((predicted - found) / np.maximum(predicted, 1)),
        "miscoverage_overall_ps": lambda: np.mean(found < positives),
        "empty_rate": lambda: np.mean(predicted == 0),
        "set_size": lambda: predicted.mean(),
        "predicted_fraction": lambda: np.mean(predicted / np.maximum(valid, 1)),
    }

    return {name: float(values[name]()) for name in names}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate a segmentation set predictor and score its test masks.

    Images are processed one at a time, so ``protocol.batch_size`` only affects
    training. Trained checkpoints are reused from the cache; probability maps are not
    cached. ``method.options`` accepts ``segmentation`` and ``calibration_kwargs``.
    The saved predictions are the per-image pixel counts, not the masks.

    Split sizes are recorded, so reports judge coverage, only when the method's
    ``loss`` is ``"miscoverage"``.

    A method with a ``coverage`` attribute (conformal mask dilation) promises each
    image that share of its foreground. ``images_below_coverage`` is then added,
    the share of images that got less, and reports judge it in place of
    ``miscoverage_overall_ps``.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"segmentation", "calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    names = list(evaluation.params["metrics"])
    unknown = set(names) - set(SEGMENTATION_METRICS)
    if unknown:
        raise ValueError(
            f"unknown segmentation metrics: {sorted(unknown)}; choose from {SEGMENTATION_METRICS}"
        )

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation, required=("calibration", "test"), cache_dir=cache_dir
    )
    if model.mode not in SEGMENTATION_MODES:
        raise ValueError("options.segmentation requires a segmentation model")

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], **(options.get("calibration_kwargs") or {}))
    predictor.eval()

    counts = []
    with torch.no_grad():
        for batch in get_dataloader(splits["test"], 1, shuffle=False):
            out = predictor(**batch)
            _, positive = _foreground(
                out["y_prob"], out["y_true"], predictor.target_class, predictor.ignore_index
            )
            valid = torch.ones_like(positive)
            if predictor.ignore_index is not None:
                truth = out["y_true"].reshape(positive.shape)
                valid = truth != predictor.ignore_index
            mask = out["y_predset"] & valid
            counts.extend(
                (int(p.sum()), int(m.sum()), int((p & m).sum()), int(v.sum()))
                for p, m, v in zip(positive, mask, valid)
            )

    predictions = dict(
        zip(("positives", "predicted", "found", "valid"), np.asarray(counts).T)
    )
    metrics = mask_metrics(**predictions, names=names)
    coverage = getattr(predictor, "coverage", None)
    if coverage is None:
        metadata = {"threshold": float(predictor.t)}
        if getattr(predictor, "certified", None) is not None:
            metadata["certified"] = predictor.certified
        judged = getattr(predictor, "loss", None) == "miscoverage"
    else:
        # the same rounding as the score, so a share equal to coverage counts as covered
        needed = np.ceil(coverage * predictions["positives"] * (1.0 - 1e-12))
        metrics["images_below_coverage"] = float(np.mean(predictions["found"] < needed))
        metadata = {"margin": predictor.margin, "coverage_metric": "images_below_coverage"}
        judged = True
    if judged:
        metadata["n_calibration"] = len(splits["calibration"])
        metadata["n_test"] = len(counts)
    result = Result("success", metrics, metadata)

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
