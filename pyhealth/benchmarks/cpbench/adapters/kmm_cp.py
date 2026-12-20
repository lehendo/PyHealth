"""KMM-CP: kernel mean matching weights and one shared weighted quantile."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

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
from pyhealth.calib.predictionset.covariate import kmm_cp_weights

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

    cal = _extract_embeddings(model, splits["calibration"], batch_size)
    test = _extract_embeddings(model, splits["test"], batch_size)
    settings = {k: method_params[k] for k in _SETTINGS if k in method_params}
    weights, _ = solve_once(
        cache_path(cache_dir, "kmmcp", settings, cal, test),
        lambda: gpu_or_cpu(
            lambda name: kmm_cp_weights(
                cal, test, device=None if name == "cpu" else name, **settings
            ),
            device,
        ),
        device,
    )
    predictor = params["method"]["class"](model, **method_params)
    predictor.calibrate(
        splits["calibration"], cal_embeddings=cal, test_embeddings=test, cal_weights=weights
    )
    predictor.eval()
    predictions = predict_classification_sets(predictor, model, splits["test"], batch_size)

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
        alpha=method_params.get("alpha"),
    )
    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)
    return result
