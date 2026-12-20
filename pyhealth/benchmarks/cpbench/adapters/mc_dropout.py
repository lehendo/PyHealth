"""Monte Carlo dropout baselines: the model itself is run with dropout on, so saved base-model outputs cannot be used."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_sets,
    require_classification_model,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.predictioninterval import MCDropoutInterval

from .regression import interval_metrics, original_units


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Run MCDropout (sets) or MCDropoutInterval (regression) on the evaluation's model.

    Nothing is calibrated for sets; a last layer with dropout is first trained on the training split when the model has none. Intervals fit their noise
    variance on the calibration split. Both run ``passes`` forward passes over the test split.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    if options.keys() - {"calibration_kwargs"} or options.get("calibration_kwargs"):
        raise ValueError("Monte Carlo dropout takes no options")
    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")
    params, splits, model = prepare_evaluation(evaluation, required=("train", "calibration", "test"), cache_dir=cache_dir)
    method_class = params["method"]["class"]
    batch_size = params["protocol"].get("batch_size", 32)
    regression = method_class is MCDropoutInterval
    if not regression:
        require_classification_model(model)
        vocabulary = validate_label_encodings(model, splits)

    predictor = method_class(model, **params["method"].get("params", {}))
    if getattr(predictor, "needs_fit", False):
        predictor.fit(splits["train"])
    predictor.calibrate(splits["calibration"])
    predictor.eval()

    if regression:
        label_key = model.label_keys[0]

        def predict_batch(batch):
            arguments = {key: batch[key] for key in (*model.feature_keys, label_key)}
            with torch.no_grad():
                out = predictor(**arguments)
            out = {name: out[name].cpu().numpy() for name in ("y_true", "y_prob", "y_interval")}
            out["patient_id"] = np.asarray([str(p) for p in batch["patient_id"]])
            return out

        predicted = collect_predictions(splits["test"], batch_size, predict_batch)
        patient_id = predicted["patient_id"]
        predictions = original_units(model, label_key, {name: predicted[name] for name in ("y_true", "y_prob", "y_interval")})
        metrics = interval_metrics(predictions["y_true"], predictions["y_prob"], predictions["y_interval"], list(params["metrics"]))
        result = Result("success", metrics, {"passes": predictor.passes, "noise_variance": predictor.noise_variance,
                                             "n_calibration": len(splits["calibration"]), "n_test": len(predictions["y_true"])})
        saved = {**predictions, "patient_id": patient_id}
    else:
        predictions = predict_classification_sets(predictor, model, splits["test"], batch_size)
        validate_multiclass_predictions(predictions, len(vocabulary))
        result = score_multiclass_predictions(
            predictions, params["metrics"], vocabulary,
            model_predictions=getattr(model, "predictions_path", None),
            n_calibration=len(splits["calibration"]),
            alpha=evaluation.params["method"].get("params", {}).get("alpha"),
        )
        result = replace(result, metadata={**result.metadata, "passes": predictor.passes, "head": predictor.head_mode})
        saved = predictions

    if cache_dir is not None:
        path = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions(saved, path)
        result = replace(result, artifact=path)
    return result
