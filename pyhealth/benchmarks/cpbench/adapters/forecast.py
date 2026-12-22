"""Conformal forecast intervals through the benchmark harness: calibrate on held-out windows, score on the test windows."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.forecast_metrics import (
    FORECAST_METRICS,
    forecast_metrics,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import collect_model_predictions

CONTEXT = "batch:x"


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"params": {"mode": "normalized"}}})
        >>> required_model_outputs(ev)["test"]
        ('y_prob', 'batch:x')
    """
    extra = (CONTEXT,) if evaluation.params["method"].get("params", {}).get("mode") == "normalized" else ()
    return {"calibration": ("y_prob", *extra), "test": ("y_prob", *extra)}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate interval widths on the calibration windows and score the test windows, in dataset order.

    ``method.options`` accepts only the harness's empty ``calibration_kwargs``. The test windows are scored in dataset order, which the
    ``"aci"`` mode treats as the stream. Metrics: see :data:`~pyhealth.benchmarks.cpbench.shared.forecast_metrics.FORECAST_METRICS`.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    if options.pop("calibration_kwargs", None):
        raise TypeError("the forecast interval methods take no calibration_kwargs")
    if options:
        raise TypeError(f"unsupported method options: {sorted(options)}")
    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")
    names = list(evaluation.params["metrics"])
    unknown = set(names) - set(FORECAST_METRICS)
    if unknown:
        raise ValueError(f"unknown forecast metrics: {sorted(unknown)}")

    fields = required_model_outputs(evaluation)
    params, splits, model = prepare_evaluation(evaluation, required=("calibration", "test"), outputs=fields, cache_dir=cache_dir)
    method = params["method"]
    intervals = method["class"](**dict(method.get("params", {})))
    parts = collect_model_predictions(model, splits, fields, params["protocol"].get("batch_size", 32))
    calibration, test = parts["calibration"], parts["test"]

    intervals.calibrate(calibration["y_prob"], calibration["y_true"], context=calibration.get(CONTEXT))
    lower, upper = intervals.intervals(test["y_prob"], context=test.get(CONTEXT), truth=test["y_true"])
    metrics = forecast_metrics(lower, upper, test["y_prob"], test["y_true"], names)
    metadata = {
        "mode": intervals.mode,
        "n_calibration": len(calibration["y_true"]),
        "n_test": len(test["y_true"]),
        "horizon": int(np.shape(test["y_true"])[1]),
        "channels": int(np.shape(test["y_true"])[2]),
    }
    if getattr(model, "predictions_path", None) is not None:
        metadata["model_predictions"] = str(model.predictions_path)
    return Result("success", metrics, metadata)
