"""KMM-CP: kernel mean matching weights and one shared weighted quantile."""

import json
import os
import pickle
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.adapters.covariate_label import _extract_embeddings
from pyhealth.benchmarks.cpbench.shared.classification import (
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
from pyhealth.benchmarks.cpbench.shared.weight_cache import (
    cache_path,
    gpu_or_cpu,
    solve_once,
)
from pyhealth.calib.predictionset.covariate import kmm_cp_weights, skmm_cp_weights

_SETTINGS = ("weight_bound", "bandwidth_multipliers", "eps", "permutations", "random_state")


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> required_model_outputs(SimpleNamespace(params={}))["test"]
        ('y_prob', 'embed')
    """
    return {"calibration": ("y_prob", "embed"), "test": ("y_prob", "embed")}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate and score KMM-CP on the declared calibration and test splits.

    The model must return ``embed``. The unlabelled test embeddings are used to
    weight the calibration points before prediction (the protocol's ``order`` is
    ``dataset`` and ``feedback`` is ``none``). The weights do not depend on the level,
    so they are computed once for all levels that share the same embeddings.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = evaluation.params["method"].get("options", {})
    # CPBench adds an empty calibration_kwargs to every method; none is supported here
    if set(options) - {"calibration_kwargs"} or options.get("calibration_kwargs"):
        raise TypeError(f"unsupported method options: {sorted(options)}")
    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )
    require_classification_model(model)
    vocabulary = validate_label_encodings(model, splits)
    batch_size = params["protocol"].get("batch_size", 32)
    device = params["protocol"].get("device", "cpu")
    method_params = deepcopy(params["method"].get("params", {}))

    selective = bool(method_params.get("selective"))
    cal = _extract_embeddings(model, splits["calibration"], batch_size)
    test = _extract_embeddings(model, splits["test"], batch_size)
    settings = {k: method_params[k] for k in _SETTINGS if k in method_params}
    if "bandwidth_multipliers" in settings:  # kmm_cp_weights calls them multipliers
        settings["multipliers"] = settings.pop("bandwidth_multipliers")
    solver = kmm_cp_weights
    if selective:  # the joint problem and refit; its own cache entries
        solver = skmm_cp_weights
        settings.update({k: method_params[k] for k in ("tau", "keep_threshold") if k in method_params})
    name_part = "skmmcp" if selective else "kmmcp"

    def solve():
        stage = os.environ.get("CPBENCH_KMM_STAGE")  # a shared folder, for problems too big for these GPUs
        if stage and len(cal) >= int(os.environ.get("CPBENCH_KMM_STAGE_MIN_N", "70000")):
            stem = cache_path(".", name_part, settings, cal, test).stem
            result = Path(stage) / f"{stem}.result.pkl"
            if result.exists():  # solved elsewhere (a larger GPU) and brought back
                with open(result, "rb") as file:
                    return pickle.load(file)[0]
            np.savez(Path(stage) / f"{stem}.npz", cal=cal, test=test, settings=json.dumps({**settings, **({"selective": True} if selective else {})}, default=list))
            raise RuntimeError(f"KMM problem of {len(cal)} calibration points staged for a larger GPU: {stem}")
        return gpu_or_cpu(
            lambda name: solver(
                cal, test, device=None if name == "cpu" else name, **settings
            ),
            device,
        )

    weights, _, *kept = solve_once(
        cache_path(cache_dir, name_part, settings, cal, test), solve, device
    )
    kept = kept[0] if kept else None
    predictor = params["method"]["class"](model, **method_params)
    predictor.calibrate(
        splits["calibration"], cal_embeddings=cal, test_embeddings=test, cal_weights=weights,
        selected=kept,
    )
    predictor.eval()
    predictions = predict_classification_sets(predictor, model, splits["test"], batch_size)

    validate_multiclass_predictions(predictions, len(vocabulary))
    n_test = len(predictions["y_true"])
    if kept is not None:  # the guarantee covers the kept test points only
        predictions = {name: values[kept] for name, values in predictions.items()}
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
        alpha=method_params.get("alpha"),
    ) if len(predictions["y_true"]) else Result(
        "success", {metric: float("nan") for metric in params["metrics"]}, {}
    )
    if kept is not None:
        result = replace(result, metadata={**result.metadata, "fraction_kept": float(kept.mean()),
                                           "n_kept": int(kept.sum()), "n_test_all": n_test})
    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        if kept is not None:
            # which test rows these are: the worst-slab and subgroup reports align by it
            predictions = {**predictions, "stream_position_row": np.flatnonzero(kept)}
        save_predictions(predictions, path)
        result = replace(result, artifact=path)
    return result
