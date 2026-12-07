"""Online evaluation: predict each test sample, then reveal its label."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    encode_binary_labels,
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
from pyhealth.calib.utils import binary_to_two_columns

from .regression import interval_metrics, original_units


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> required_model_outputs(None)
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
    """
    return {"calibration": ("y_prob",), "test": ("y_prob",)}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate an online method and score its predictions on the test stream.

    The test part is processed in dataset order and each label is given to the method
    after its own prediction (``protocol.feedback`` must be ``"immediate"``). Dataset
    order is not necessarily time order. ``method.options`` accepts only
    ``calibration_kwargs``.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="immediate")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )
    if model.mode not in ("multiclass", "binary", "regression"):
        raise ValueError("online methods need a multiclass, binary or regression model")

    regression = model.mode == "regression"
    vocabulary = None if regression else validate_label_encodings(model, splits)
    label_key = model.label_keys[0]
    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], **(options.get("calibration_kwargs") or {}))
    predictor.eval()

    def predict_batch(batch):
        arguments = {key: batch[key] for key in model.feature_keys}
        arguments[label_key] = batch[label_key]  # feedback, used after each prediction
        with torch.no_grad():
            out = predictor(**arguments)
        truth = torch.as_tensor(batch[label_key]).cpu().numpy()
        probabilities = out["y_prob"].detach().cpu().numpy()
        if regression:
            return {
                "y_true": truth.reshape(-1),
                "y_prob": probabilities.reshape(-1),
                "y_interval": out["y_interval"].detach().cpu().numpy(),
            }
        if model.mode == "binary":
            truth = encode_binary_labels(truth)
            probabilities = binary_to_two_columns(probabilities)
        return {
            "y_true": truth,
            "y_prob": probabilities,
            "y_predset": out["y_predset"].detach().cpu().numpy(),
        }

    predictions = collect_predictions(
        splits["test"], params["protocol"].get("batch_size", 32), predict_batch
    )
    cached_outputs = getattr(model, "predictions_path", None)

    if regression:
        predictions = original_units(model, label_key, predictions)
        metrics = interval_metrics(
            predictions["y_true"],
            predictions["y_prob"],
            predictions["y_interval"],
            list(params["metrics"]),
        )
        result = Result("success", metrics, {})
    else:
        validate_multiclass_predictions(predictions, len(vocabulary))
        result = score_multiclass_predictions(
            predictions,
            params["metrics"],
            vocabulary,
            alpha=params["method"].get("params", {}).get("alpha"),
        )

    metadata = {**result.metadata, "final_alpha": float(predictor.alpha_t)}
    if cached_outputs is not None:
        metadata["model_predictions"] = str(cached_outputs)
    result = replace(result, metadata=metadata)

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
