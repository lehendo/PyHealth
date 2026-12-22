"""Held-out multilabel evaluation of threshold-based set predictors."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_sets,
    validate_label_encodings,
)
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.benchmarks.cpbench.shared.set_metrics import (
    DDI_METRICS,
    MULTILABEL_METRICS,
    ddi_matrix,
    multilabel_set_metrics,
)
from pyhealth.metrics import multilabel_metrics_fn

from . import segmentation
from .favmac import validate_multilabel_predictions


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"class": dict}})
        >>> required_model_outputs(ev)["test"]
        ('y_prob',)
    """
    return {"calibration": ("y_prob",), "test": ("y_prob",)}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate a multilabel set predictor and score its test sets.

    Metrics may be PyHealth's multilabel names or ``false_negative_rate``,
    ``false_discovery_rate`` and ``empty_rate``. ``method.options`` accepts only
    ``calibration_kwargs``. Execution uses dataset order without feedback.

    ``method.options.segmentation: true`` runs a segmentation model instead (see
    :mod:`~pyhealth.benchmarks.cpbench.adapters.segmentation`).

    Split sizes are recorded, so reports judge coverage, only when the method's
    ``loss`` is ``"miscoverage"``: with the false negative rate the target is not a
    coverage level.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    if options.get("segmentation"):
        return segmentation.run(evaluation, cache_dir)
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    if model.mode != "multilabel":
        raise ValueError("this method requires a multilabel model")

    vocabulary = validate_label_encodings(model, splits)
    arguments = dict(params["method"].get("params", {}))
    predictor = params["method"]["class"](model, **arguments)
    needs_ddi = getattr(params["method"]["class"], "needs_ddi_adjacency", False)
    adjacency = (
        ddi_matrix(vocabulary)
        if needs_ddi or set(params["metrics"]) & set(DDI_METRICS)
        else None
    )
    calibration_kwargs = dict(options.get("calibration_kwargs") or {})
    if needs_ddi:
        calibration_kwargs["ddi_adjacency"] = adjacency
    predictor.calibrate(splits["calibration"], **calibration_kwargs)

    predictor.eval()
    predictions = predict_classification_sets(
        predictor, model, splits["test"], params["protocol"].get("batch_size", 32)
    )
    validate_multilabel_predictions(predictions, len(vocabulary))

    names = list(params["metrics"])
    extra = [name for name in names if name in MULTILABEL_METRICS]
    native = [name for name in names if name not in MULTILABEL_METRICS]
    metrics = dict(multilabel_metrics_fn(**predictions, metrics=native)) if native else {}
    if extra:
        metrics.update(
            multilabel_set_metrics(
                predictions["y_true"], predictions["y_predset"], extra, predictions["y_prob"],
                ddi_adjacency=adjacency,
            )
        )

    metadata = {"class_labels": sorted(vocabulary, key=vocabulary.get)}
    if getattr(model, "predictions_path", None) is not None:
        metadata["model_predictions"] = str(model.predictions_path)
    if getattr(predictor, "certified", None) is not None:
        metadata["certified"] = bool(predictor.certified)
    if getattr(predictor, "loss", None) == "miscoverage":
        metadata["n_calibration"] = len(splits["calibration"])
        metadata["n_test"] = len(predictions["y_true"])
    result = Result("success", metrics, metadata)

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
