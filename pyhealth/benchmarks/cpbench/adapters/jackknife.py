"""CV+, CV-minmax and jackknife+-after-bootstrap: intervals from resampled models and the training data's residuals."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    _model_cache_key,
    cv_fold_of_row,
    prediction_cache_path,
    prepare_bootstrap_model,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.benchmarks.cpbench.shared.reuse import charge, once
from pyhealth.calib.predictioninterval import CVPlus, bootstrap_indices

from .regression import fit_once, interval_metrics, original_units

#: the levels of the benchmark: the intervals of a redraw are computed for all of them at once and reused by the run of each level
LEVELS = (0.01, 0.05, 0.1, 0.2)


def _group_of_row(train):
    """Patient id (as an integer code) of each training row."""
    groups = np.full(len(train), -1, dtype=int)
    for code, rows in enumerate(train.patient_to_index.values()):
        groups[list(rows)] = code
    if (groups < 0).any():
        raise RuntimeError("some training rows belong to no patient")
    return groups


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Run CV+ / CV-minmax (``k`` folds of patients) or jackknife+-after-bootstrap (``n_models`` bootstrap samples) on a regression task.

    ``method.options.ensemble`` gives ``k`` (default 10) for CV+, ``n_models`` (default 30) and ``block_size`` (default 1) for the bootstrap. Each member is the
    evaluation's model trained on its part of the training split, cached like any model (bootstrap members are the same as EnbPI's, so they are shared with it) and
    shared by re-draws, so is the fit of the residuals, which depends on neither the level nor the calibration draw. The calibration split is not used: the training
    split's out-of-sample residuals take its place. For the bootstrap, a model counts as out of bag for a row only if it saw no row of the row's patient.

    A prediction costs a pass over all training residuals, so the test rows of a re-draw are predicted once for every level of :data:`LEVELS` and cached with the
    fit; the run of each level reads its own column. The saved predictions carry ``patient_id`` so that the subgroup report can match rows to the base model's order.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs", "ensemble"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    if options.get("calibration_kwargs"):
        raise ValueError("these methods take no calibration_kwargs")
    ensemble = dict(options.get("ensemble") or {})
    cross_validation = evaluation.params["method"]["class"] is CVPlus
    allowed = {"k"} if cross_validation else {"n_models", "block_size"}
    if ensemble.keys() - allowed:
        raise ValueError(f"unknown ensemble settings: {sorted(ensemble.keys() - allowed)}")
    k = ensemble.get("k", 10)
    n_models, block_size = (k, 1) if cross_validation else (ensemble.get("n_models", 30), ensemble.get("block_size", 1))

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    def member(index):
        params = dict(evaluation.params)
        member_spec = {"cv": {"index": index, "k": k}} if cross_validation else {"bootstrap": {"index": index, "n_models": n_models, "block_size": block_size}}
        params["protocol"] = {**params["protocol"], **member_spec}
        return Evaluation(params)

    params, splits, first = prepare_evaluation(member(0), required=("train", "test"), cache_dir=cache_dir)
    if first.mode != "regression":
        raise ValueError("these methods require a regression model")
    seed = params["protocol"].get("seed", 0)
    models = [first] + [prepare_bootstrap_model(dict(member(index).params), splits, cache_dir) for index in range(1, n_models)]
    method_params = params["method"].get("params", {})
    if cross_validation:
        predictor = params["method"]["class"](models, cv_fold_of_row(splits["train"], k, seed), **method_params)
    else:
        rows = bootstrap_indices(len(splits["train"]), n_models, block_size, seed)
        predictor = params["method"]["class"](models, rows, groups=_group_of_row(splits["train"]), **method_params)
    others = [dict(member(index).params) for index in range(1, n_models)]
    fit_once(predictor, splits["train"], params, cache_dir, others)
    predictor.eval()
    label_key = first.label_keys[0]
    levels = LEVELS if any(abs(predictor.alpha - level) < 1e-12 for level in LEVELS) else (predictor.alpha,)
    column = min(range(len(levels)), key=lambda i: abs(levels[i] - predictor.alpha))

    def predict_batch(batch):
        arguments = {key: batch[key] for key in (*first.feature_keys, label_key)}
        with torch.no_grad():
            out = predictor.forward_many(levels, **arguments)
        out["patient_id"] = np.asarray([str(p) for p in batch["patient_id"]])
        return out

    def predict_test():
        return collect_predictions(splits["test"], params["protocol"].get("batch_size", 32), predict_batch)

    path = None
    if cache_dir is not None:
        spec = {k_: v for k_, v in method_params.items() if k_ != "alpha"}
        name = Evaluation({"method": type(predictor), "settings": spec, "levels": list(levels), "members": [n_models, block_size, k], "redraw": params["protocol"].get("redraw"), "seed": seed}).id[:32]
        path = Path(cache_dir) / "cpbench" / "helpers" / _model_cache_key(params) / f"intervals-{name}.pkl"
    predicted, spent, reused = once(path, predict_test)
    if reused:
        charge(spent)

    patient_id = predicted["patient_id"]
    predictions = original_units(first, label_key, {"y_true": predicted["y_true"], "y_prob": predicted["y_prob"], "y_interval": predicted["y_intervals"][:, column, :]})
    metrics = interval_metrics(predictions["y_true"], predictions["y_prob"], predictions["y_interval"], list(params["metrics"]))
    metadata = {
        "n_models": n_models,
        "n_train": len(splits["train"]),
        "n_residuals": int(len(predictor.errors)),
        "n_test": len(predictions["y_true"]),
    }
    result = Result("success", metrics, metadata)
    if cache_dir is not None:
        artifact = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions({**predictions, "patient_id": patient_id}, artifact)
        result = replace(result, artifact=artifact)
    return result
