"""Deep ensembles: several models of one recipe, trained on the same split from different seeds."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    BATCH_PREFIX,
    predict_classification_sets,
    require_classification_model,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions

# The paper's ensemble size.
SIZE = 5


def _check_same_rows(first, other):
    """Cached members serve rows by position, so their rows must be the same samples."""
    if not hasattr(first, "predictions"):  # real models read the samples themselves
        return
    for role in ("calibration", "test"):
        # patient ids are cached only for runs with re-draws; labels always are
        names = {"y_true", BATCH_PREFIX + "patient_id"} & first.predictions[role].keys() | {"y_true"}
        for name in sorted(names):
            if not np.array_equal(first.predictions[role][name], other.predictions[role][name]):
                raise RuntimeError(f"ensemble members disagree on the {role} rows ({name})")


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Run DeepEnsemble on ``method.options.ensemble.size`` members (default 5).

    Member 0 is the evaluation's own model, so a model already trained for other
    methods is reused. Members 1, 2, ... are the same recipe on the same training
    split with their own initialisation and shuffling seed, cached like any model.
    Nothing is calibrated; the test split is scored with the averaged probabilities.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"ensemble", "calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    if options.get("calibration_kwargs"):
        raise ValueError("DeepEnsemble takes no calibration_kwargs")
    ensemble = dict(options.get("ensemble") or {})
    if ensemble.keys() - {"size"}:
        raise ValueError(f"unknown ensemble settings: {sorted(ensemble.keys() - {'size'})}")
    size = ensemble.get("size", SIZE)
    if not isinstance(size, int) or size < 2:
        raise ValueError(f"ensemble size must be an integer of at least 2, got {size!r}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    def member(index):
        params = dict(evaluation.params)
        if index:
            params["protocol"] = {**params["protocol"], "member": {"index": index}}
        return Evaluation(params)

    params, splits, first = prepare_evaluation(
        member(0),
        required=("calibration", "test"),
        outputs={"calibration": ("y_prob",), "test": ("y_prob",)},
        cache_dir=cache_dir,
    )
    require_classification_model(first)
    vocabulary = validate_label_encodings(first, splits)

    models = [first]
    for index in range(1, size):
        _, _, model = prepare_evaluation(
            member(index),
            required=("calibration", "test"),
            outputs={"calibration": ("y_prob",), "test": ("y_prob",)},
            cache_dir=cache_dir,
        )
        _check_same_rows(first, model)
        models.append(model)

    predictor = params["method"]["class"](models, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"])
    predictor.eval()
    predictions = predict_classification_sets(
        predictor, first, splits["test"], params["protocol"].get("batch_size", 32)
    )
    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(first, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
        alpha=evaluation.params["method"].get("params", {}).get("alpha"),
    )
    result = replace(result, metadata={**result.metadata, "members": size})
    if cache_dir is not None:
        path = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
