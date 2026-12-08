"""EnbPI: train a bootstrap ensemble, then stream calibration and test data."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_bootstrap_model,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.predictioninterval import bootstrap_indices

from .regression import fit_once, interval_metrics, original_units


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Run EnbPI on a regression task.

    ``method.options.ensemble`` gives ``n_models`` (default 30) and ``block_size``
    (default 1). Each member is the evaluation's model trained on its bootstrap sample
    of the training split, cached like any model and shared by re-draws. So is the
    fit, which depends on neither the level nor the calibration draw. The
    calibration split is then run through the online update (``stream_calibration:
    false`` skips it), and the test split is streamed with each outcome used after its
    own prediction (``protocol.feedback`` must be ``"immediate"``).

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs", "ensemble", "stream_calibration"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    if options.get("calibration_kwargs"):
        raise ValueError("EnbPI takes no calibration_kwargs")
    ensemble = dict(options.get("ensemble") or {})
    unknown = ensemble.keys() - {"n_models", "block_size"}
    if unknown:
        raise ValueError(f"unknown ensemble settings: {sorted(unknown)}")
    n_models = ensemble.get("n_models", 30)
    block_size = ensemble.get("block_size", 1)

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="immediate")

    def member(index):
        params = dict(evaluation.params)
        params["protocol"] = {
            **params["protocol"],
            "bootstrap": {"index": index, "n_models": n_models, "block_size": block_size},
        }
        return Evaluation(params)

    params, splits, first = prepare_evaluation(
        member(0), required=("train", "calibration", "test"), cache_dir=cache_dir
    )
    if first.mode != "regression":
        raise ValueError("EnbPI requires a regression model")
    rows = bootstrap_indices(
        len(splits["train"]), n_models, block_size, params["protocol"].get("seed", 0)
    )
    models = [first] + [
        prepare_bootstrap_model(dict(member(index).params), splits, cache_dir)
        for index in range(1, n_models)
    ]

    predictor = params["method"]["class"](models, rows, **params["method"].get("params", {}))
    others = [dict(member(index).params) for index in range(1, n_models)]
    fit_once(predictor, splits["train"], params, cache_dir, others)
    streamed = options.get("stream_calibration", True)
    if streamed:
        predictor.calibrate(splits["calibration"])
    predictor.eval()
    label_key = first.label_keys[0]

    def predict_batch(batch):
        arguments = {key: batch[key] for key in first.feature_keys}
        arguments[label_key] = batch[label_key]  # feedback, used after each prediction
        with torch.no_grad():
            out = predictor(**arguments)
        return {
            "y_true": torch.as_tensor(batch[label_key]).cpu().numpy().reshape(-1),
            "y_prob": out["y_prob"].detach().cpu().numpy().reshape(-1),
            "y_interval": out["y_interval"].detach().cpu().numpy(),
        }

    predictions = collect_predictions(
        splits["test"], params["protocol"].get("batch_size", 32), predict_batch
    )
    predictions = original_units(first, label_key, predictions)
    metrics = interval_metrics(
        predictions["y_true"],
        predictions["y_prob"],
        predictions["y_interval"],
        list(params["metrics"]),
    )
    metadata = {
        "n_models": n_models,
        "n_train": len(splits["train"]),
        "n_streamed_calibration": len(splits["calibration"]) if streamed else 0,
        "n_test": len(predictions["y_true"]),
    }
    result = Result("success", metrics, metadata)

    if cache_dir is not None:
        path = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
