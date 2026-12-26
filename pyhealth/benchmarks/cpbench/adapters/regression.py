"""Held-out evaluation of conformal prediction intervals for regression."""

import hashlib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    _model_cache_key,
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.benchmarks.cpbench.shared.reuse import charge, once

INTERVAL_METRICS = (
    "miscoverage_overall_ps",
    "set_size",
    "interval_width",
    "median_interval_width",
    "mae",
)


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Methods that fit a helper model also need the training split and embeddings.

    Examples:
        >>> from types import SimpleNamespace
        >>> plain = SimpleNamespace(needs_fit=False, needs_embeddings=False)
        >>> required_model_outputs(SimpleNamespace(params={"method": {"class": plain}}))
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
    """
    method = evaluation.params["method"]["class"]
    fields = ("y_prob", "embed") if method.needs_embeddings else ("y_prob",)
    roles = ("train", "calibration", "test") if method.needs_fit else ("calibration", "test")

    return {role: fields for role in roles}


def original_units(model, label_key, predictions):
    """Undo the label processor's normalization on targets, predictions and bounds.

    Examples:
        >>> predictions = original_units(model, "los", predictions)  # doctest: +SKIP
    """
    processor = model.dataset.output_processors[label_key]
    center = getattr(processor, "center", None)
    scale = getattr(processor, "scale", None)
    if center is None or scale is None:
        return predictions
    return {name: values * scale + center for name, values in predictions.items()}


def interval_metrics(y_true, y_prob, y_interval, names):
    """Metrics of intervals, all in the units of the arrays given.

    ``miscoverage_overall_ps`` is the share of true values outside their interval,
    ``interval_width`` the mean length (``set_size`` is the same number, the size of
    an interval), ``median_interval_width`` the median length and ``mae`` the mean
    absolute error of the point prediction. A crossed interval has length 0.

    Examples:
        >>> out = interval_metrics(
        ...     [1.0, 5.0], [1.5, 2.0], [[0.0, 2.0], [1.0, 3.0]],
        ...     ["miscoverage_overall_ps", "interval_width", "mae"],
        ... )
        >>> out["miscoverage_overall_ps"], out["interval_width"], out["mae"]
        (0.5, 2.0, 1.75)
    """
    unknown = set(names) - set(INTERVAL_METRICS)
    if unknown:
        raise ValueError(
            f"unknown interval metrics: {sorted(unknown)}; choose from {INTERVAL_METRICS}"
        )
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    point = np.asarray(y_prob, dtype=float).reshape(-1)
    bounds = np.asarray(y_interval, dtype=float)
    lower, upper = bounds[:, 0], bounds[:, 1]
    width = np.maximum(upper - lower, 0.0)
    values = {
        "miscoverage_overall_ps": lambda: np.mean((truth < lower) | (truth > upper)),
        "set_size": lambda: width.mean(),
        "interval_width": lambda: width.mean(),
        "median_interval_width": lambda: np.median(width),
        "mae": lambda: np.mean(np.abs(truth - point)),
    }

    return {name: float(values[name]()) for name in names}


def fit_once(predictor, train, params, cache_dir, members=()):
    """Fit the method's helper model once per trained model.

    The helper learns from the training data, which re-draws, tune candidates and, for
    some methods, levels share, so with a cache it is saved and reused; a random forest
    on a large training set takes hours. It is seeded with the training seed rather
    than each re-draw's method seed. ``predictor.fit_params`` names the settings that
    change what is learned. ``members`` are the params of the other models of an
    ensemble, whose weights the helper depends on too.

    Examples:
        >>> fit_once(predictor, splits["train"], params, "cache")  # doctest: +SKIP
    """
    if "random_state" in predictor.fit_params:
        predictor.random_state = params["protocol"].get("seed", 0)
    if cache_dir is None:
        predictor.fit(train)
        return
    root = Path(cache_dir) / "cpbench"
    key = _model_cache_key(params)
    # a retrained model has other weights, so its helpers are others too
    weights = hashlib.sha256()
    for model in (key, *map(_model_cache_key, members)):
        weights.update((root / "checkpoints" / model / "model.ckpt").read_bytes())
    settings = {name: getattr(predictor, name) for name in predictor.fit_params}
    name = Evaluation({"method": type(predictor), "settings": settings}).id[:32]
    path = root / "helpers" / key / f"{name}-{weights.hexdigest()[:16]}.pkl"

    def fit():
        predictor.fit(train)
        return predictor.fit_state()

    state, spent, reused = once(path, fit)
    if reused:  # a fit made here was timed as it ran
        predictor.load_fit_state(state)
        charge(spent)


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate an interval method and score its test intervals.

    Metrics are computed in the label's original units: normalization applied by the
    label processor is undone on targets, predictions and bounds.
    ``method.options`` accepts only ``calibration_kwargs``.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    outputs = required_model_outputs(evaluation)
    params, splits, model = prepare_evaluation(
        evaluation, required=tuple(outputs), outputs=outputs, cache_dir=cache_dir
    )
    if model.mode != "regression":
        raise ValueError("this method requires a regression model")

    batch_size = params["protocol"].get("batch_size", 32)
    label_key = model.label_keys[0]
    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    if predictor.needs_fit:
        fit_once(predictor, splits["train"], params, cache_dir)
    predictor.calibrate(splits["calibration"], **(options.get("calibration_kwargs") or {}))
    predictor.eval()

    def predict_batch(batch):
        features = {key: batch[key] for key in model.feature_keys}
        with torch.no_grad():
            out = predictor(**features)
        return {
            "y_true": torch.as_tensor(batch[label_key]).cpu().numpy().reshape(-1),
            "y_prob": out["y_prob"].detach().cpu().numpy().reshape(-1),
            "y_interval": out["y_interval"].detach().cpu().numpy(),
        }

    predictions = collect_predictions(splits["test"], batch_size, predict_batch)

    predictions = original_units(model, label_key, predictions)

    metrics = interval_metrics(
        predictions["y_true"],
        predictions["y_prob"],
        predictions["y_interval"],
        list(params["metrics"]),
    )
    metadata = {
        "n_calibration": len(splits["calibration"]),
        "n_test": len(predictions["y_true"]),
    }
    if getattr(model, "predictions_path", None) is not None:
        metadata["model_predictions"] = str(model.predictions_path)
    result = Result("success", metrics, metadata)

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
