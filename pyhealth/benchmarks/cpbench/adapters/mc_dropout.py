"""Monte Carlo dropout baselines: the model itself is run with dropout on, so saved base-model outputs cannot be used."""

import hashlib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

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
    _model_cache_key,
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.benchmarks.cpbench.shared.reuse import charge, once
from pyhealth.calib.predictioninterval import MCDropoutInterval
from pyhealth.calib.predictionset.mc_dropout import top_probability_sets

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

    settings = dict(params["method"].get("params", {}))
    alpha = settings.get("alpha", 0.1)

    def sample():
        """Everything that does not depend on the level: the fit, the calibration and the passes over the test split."""
        predictor = method_class(model, **settings)
        if getattr(predictor, "needs_fit", False):
            predictor.fit(splits["train"])
        predictor.calibrate(splits["calibration"])
        predictor.eval()
        if not regression:
            predictions = predict_classification_sets(predictor, model, splits["test"], batch_size)
            return predictions, {"passes": predictor.passes, "head": predictor.head_mode}
        label_key = model.label_keys[0]

        def predict_batch(batch):
            arguments = {key: batch[key] for key in (*model.feature_keys, label_key)}
            with torch.no_grad():
                out = predictor(**arguments)
            out = {name: out[name].cpu().numpy() for name in ("y_true", "y_prob", "y_std")}
            out["patient_id"] = np.asarray([str(p) for p in batch["patient_id"]])
            return out

        info = {"passes": predictor.passes, "noise_variance": predictor.noise_variance}
        return collect_predictions(splits["test"], batch_size, predict_batch), info

    path = None
    if cache_dir is not None:
        tag = repr((method_class.__name__, sorted((k, v) for k, v in settings.items() if k != "alpha"), params["protocol"].get("seed"),
                    params["protocol"].get("redraw"), len(splits["calibration"]), len(splits["test"])))
        path = Path(cache_dir) / "cpbench" / "helpers" / _model_cache_key(params) / f"mc-{hashlib.sha256(tag.encode()).hexdigest()[:16]}.pkl"
    (sampled, info), spent, reused = once(path, sample)
    if reused:
        charge(spent)

    if regression:
        label_key = model.label_keys[0]
        half = norm.ppf(1 - alpha / 2) * np.asarray(sampled["y_std"]).reshape(-1)
        mean = np.asarray(sampled["y_prob"]).reshape(-1)
        interval = np.stack([mean - half, mean + half], axis=1).astype(np.float32)
        predictions = original_units(model, label_key, {"y_true": sampled["y_true"], "y_prob": sampled["y_prob"], "y_interval": interval})
        metrics = interval_metrics(predictions["y_true"], predictions["y_prob"], predictions["y_interval"], list(params["metrics"]))
        result = Result("success", metrics, {**info, "n_calibration": len(splits["calibration"]), "n_test": len(predictions["y_true"])})
        saved = {**predictions, "patient_id": sampled["patient_id"]}
    else:
        predictions = dict(sampled)
        predictions["y_predset"] = top_probability_sets(torch.as_tensor(predictions["y_prob"]), alpha).numpy()
        validate_multiclass_predictions(predictions, len(vocabulary))
        result = score_multiclass_predictions(
            predictions, params["metrics"], vocabulary,
            model_predictions=getattr(model, "predictions_path", None),
            n_calibration=len(splits["calibration"]),
            alpha=evaluation.params["method"].get("params", {}).get("alpha"),
        )
        result = replace(result, metadata={**result.metadata, **info})
        saved = predictions

    if cache_dir is not None:
        path = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions(saved, path)
        result = replace(result, artifact=path)
    return result
