"""Competing-risks cause sets: coverage of the horizon label under right censoring."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.predictionset.competing_risks import (
    censoring_survival,
    horizon_labels,
)

CAUSE_SET_METRICS = (
    "coverage_ipcw",
    "coverage_complete",
    "mean_set_size",
    "empty_rate",
    "full_rate",
    "accuracy_ipcw",
    "coverage_ipcw_label0",
    "coverage_ipcw_label1",
    "coverage_ipcw_label2",
)


def cause_set_metrics(duration, event, sets, prob, horizon, names):
    """Metrics of cause sets on right-censored test data.

    ``coverage_complete`` is the coverage among label-complete subjects, which censoring can bias. ``coverage_ipcw`` weights each label-complete subject by
    ``1 / G(m)`` with ``G`` the Kaplan-Meier censoring curve of the test data (it assumes censoring independent of the covariates and outcome), dividing by the number
    of subjects; ``coverage_ipcw_labelK`` is the same coverage among subjects whose horizon label is ``K`` (the weighted sum over the weighted count of that label).
    ``accuracy_ipcw`` weights the top label's agreement the same way. ``mean_set_size``, ``empty_rate`` and ``full_rate`` use every test subject.

    Examples:
        >>> sets = np.array([[True, False, False], [False, True, False], [True, True, True], [False, False, False]])
        >>> prob = np.array([[.6, .3, .1], [.2, .7, .1], [.3, .3, .4], [.5, .3, .2]])
        >>> out = cause_set_metrics([5.0, 5.0, 5.0, 5.0], [0, 1, 2, 0], sets, prob, 4.0, ["coverage_ipcw", "mean_set_size", "empty_rate", "full_rate"])
        >>> out["coverage_ipcw"], out["mean_set_size"], out["empty_rate"], out["full_rate"]
        (0.5, 1.25, 0.25, 0.25)
    """
    unknown = set(names) - set(CAUSE_SET_METRICS)
    if unknown:
        raise ValueError(f"unknown cause-set metrics: {sorted(unknown)}; choose from {CAUSE_SET_METRICS}")
    sets = np.asarray(sets, dtype=bool)
    prob = np.asarray(prob, dtype=float)
    duration = np.asarray(duration, dtype=float).reshape(-1)
    event = np.asarray(event).reshape(-1).astype(int)
    labels, complete, m = horizon_labels(duration, event, horizon)
    weight = np.zeros(len(duration))
    weight[complete] = 1.0 / censoring_survival(duration, event == 0, m[complete])
    covered = sets[np.arange(len(labels)), labels]
    correct = prob.argmax(axis=1) == labels
    out = {}
    for name in names:
        if name == "coverage_ipcw":
            out[name] = (weight * covered).sum() / len(duration)
        elif name == "coverage_complete":
            out[name] = covered[complete].mean() if complete.any() else float("nan")
        elif name == "mean_set_size":
            out[name] = sets.sum(axis=1).mean()
        elif name == "empty_rate":
            out[name] = (sets.sum(axis=1) == 0).mean()
        elif name == "full_rate":
            out[name] = sets.all(axis=1).mean()
        elif name == "accuracy_ipcw":
            out[name] = (weight * correct).sum() / len(duration)
        else:
            label = int(name[len("coverage_ipcw_label"):])
            share = weight * (labels == label)
            out[name] = (share * covered).sum() / share.sum() if share.sum() > 0 else float("nan")
    return {name: float(out[name]) for name in names}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate a cause-set method and score its test sets.

    The censoring curve of the weighted procedure comes from the training split; the model is trained once and its checkpoint reused from the cache.
    ``method.options`` accepts ``calibration_kwargs``.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    names = list(evaluation.params["metrics"])
    unknown = set(names) - set(CAUSE_SET_METRICS)
    if unknown:
        raise ValueError(f"unknown cause-set metrics: {sorted(unknown)}; choose from {CAUSE_SET_METRICS}")
    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(evaluation, required=("calibration", "test", "train"), cache_dir=cache_dir)
    method = params["method"]["class"]
    predictor = method(model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], splits["train"], **(options.get("calibration_kwargs") or {}))
    predictor.eval()
    keys = (*model.feature_keys, *model.label_keys)

    def predict_batch(batch):
        arguments = {key: batch[key] for key in keys}
        with torch.no_grad():
            out = predictor(**arguments)
        return {"y_true": out["y_true"].detach().cpu().numpy(), "y_prob": out["y_prob"].detach().cpu().numpy(), "y_set": out["y_set"].detach().cpu().numpy()}

    predictions = collect_predictions(splits["test"], params["protocol"].get("batch_size", 32), predict_batch)
    duration, event = predictions["y_true"][:, 0], predictions["y_true"][:, 1]
    metrics = cause_set_metrics(duration, event, predictions["y_set"], predictions["y_prob"], predictor.horizon, names)
    _, complete, _ = horizon_labels(duration, event, predictor.horizon)
    metadata = {
        "n_calibration": len(splits["calibration"]),
        "n_calibration_complete": predictor.num_complete,
        "n_test": len(duration),
        "test_label_complete_fraction": float(complete.mean()),
        "q_hat": None if predictor.q_hat is None or not np.isfinite(predictor.q_hat) else float(predictor.q_hat),
    }
    result = Result("success", metrics, metadata)
    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)
    return result
