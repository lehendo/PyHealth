"""Conformal outlier detection on a trained model's outputs: inliers are the source data, outliers the held-out target."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import collect_model_predictions
from pyhealth.benchmarks.cpbench.shared.outlier_metrics import OUTLIER_METRICS, outlier_metrics
from pyhealth.benchmarks.cpbench.shared.redraws import calibration_rows
from pyhealth.calib.outlier.scores import SCORES

PATIENT_IDS = "batch:patient_id"


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"params": {"score": "knn"}}})
        >>> required_model_outputs(ev)["train"]
        ('embed',)
    """
    scorer = SCORES[evaluation.params["method"].get("params", {}).get("score", "msp")]
    fields = {"calibration": (*scorer.needs, PATIENT_IDS), "test": tuple(scorer.needs)}
    if scorer.needs_train:
        fields["train"] = tuple(name for name in scorer.needs_train if name != "y_true") or ("y_prob",)
    return fields


def _take(part, rows):
    count = len(part["y_true"])
    return {key: value[rows] for key, value in part.items() if isinstance(value, np.ndarray) and len(value) == count}


def _join(first, second, keys):
    return {key: np.concatenate([first[key], second[key]]) for key in keys}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Detect outliers among a mixture of source inliers and target outliers, controlling the false discovery rate.

    The calibration split of the protocol is the source: its patients are divided at random (by seed and re-draw)
    into inliers used for calibration and inliers held out for testing. The test split is the target (a held-out
    hospital, period, image source or disease class): its rows are the outliers. The test mixture keeps the
    outliers' share at ``method.options.outlier_share`` (default 0.2) by thinning whichever side has more rows, so
    the share does not depend on the sizes of the data. The score is fitted on the training split's outputs when
    it needs them. Needs a protocol with ``redraw`` (``calibrate_on: [source, pool]``). ``method.options`` accepts
    only ``outlier_share`` (and the harness's empty ``calibration_kwargs``). Metrics: see :data:`~pyhealth.benchmarks.cpbench.shared.outlier_metrics.OUTLIER_METRICS`.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    if options.pop("calibration_kwargs", None):            # the harness adds an empty one to every method
        raise TypeError("the outlier detector takes no calibration_kwargs")
    unknown = options.keys() - {"outlier_share"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    share = float(options.get("outlier_share", 0.2))
    if not 0.0 < share < 1.0:
        raise ValueError(f"outlier_share must be in (0, 1), got {share}")
    protocol = evaluation.params["protocol"]
    require_protocol(protocol, order="dataset", feedback="none")
    redraw = protocol.get("redraw")
    if not redraw or redraw.get("calibrate_on") != "source":
        raise ValueError("outlier detection needs re-draws with calibrate_on: [source, pool] (inliers = source)")
    names = list(evaluation.params["metrics"])
    unknown_metrics = set(names) - set(OUTLIER_METRICS)
    if unknown_metrics:
        raise ValueError(f"unknown outlier metrics: {sorted(unknown_metrics)}")

    fields = required_model_outputs(evaluation)
    params, splits, model = prepare_evaluation(
        evaluation, required=("calibration", "test"), outputs=fields, cache_dir=cache_dir
    )
    method = params["method"]
    detector = method["class"](**dict(method.get("params", {})))
    parts = collect_model_predictions(model, splits, fields, protocol.get("batch_size", 32))

    source, target = parts["calibration"], parts["test"]
    seed, index = protocol["seed"], redraw["index"]
    for_calibration = calibration_rows(
        source[PATIENT_IDS], seed=seed, index=index, calibration_fraction=0.5
    )
    calibration = _take(source, for_calibration)
    inliers = _take(source, ~for_calibration)
    outliers = target
    if not len(calibration["y_true"]) or not len(inliers["y_true"]) or not len(outliers["y_true"]):
        raise ValueError("calibration inliers, test inliers and outliers must all be non-empty")

    rng = np.random.default_rng([seed, index, 3])
    n_in, n_out = len(inliers["y_true"]), len(outliers["y_true"])
    want_out = int(round(share / (1.0 - share) * n_in))
    if n_out > want_out:
        outliers = _take(outliers, np.sort(rng.choice(n_out, max(want_out, 1), replace=False)))
    else:
        want_in = int(round((1.0 - share) / share * n_out))
        if n_in > want_in:
            inliers = _take(inliers, np.sort(rng.choice(n_in, max(want_in, 1), replace=False)))

    keys = [name for name in detector.needs if name in inliers and name in outliers]
    if len(keys) != len(detector.needs):
        raise ValueError(f"the model outputs lack {sorted(set(detector.needs) - set(keys))}")
    test = _join(inliers, outliers, keys)
    is_outlier = np.concatenate(
        [np.zeros(len(inliers["y_true"]), dtype=bool), np.ones(len(outliers["y_true"]), dtype=bool)]
    )

    detector.fit(parts["train"] if detector.needs_train else {})
    detector.calibrate(calibration)
    found = detector.detect(test)

    metrics = outlier_metrics(
        is_outlier, found["score"], found["p_value"], found["rejected"], names,
        n_calibration=len(calibration["y_true"]),
    )
    metadata = {
        "score": detector.scorer.name,
        "procedure": detector.procedure,
        "outlier_share": share,
        "n_calibration": int(len(calibration["y_true"])),
        "n_inliers": int((~is_outlier).sum()),
        "n_outliers": int(is_outlier.sum()),
    }
    if getattr(model, "predictions_path", None) is not None:
        metadata["model_predictions"] = str(model.predictions_path)

    return Result("success", metrics, metadata)
