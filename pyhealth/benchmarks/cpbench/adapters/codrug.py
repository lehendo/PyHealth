"""CoDrug: kernel density ratio weights with cross-validated bandwidths."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.adapters.covariate_label import (
    _extract_embeddings,
    _RowEmbeddings,
)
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
from pyhealth.calib.predictionset.covariate.codrug import select_bandwidth
from pyhealth.calib.utils import prepare_numpy_dataset

_SETTINGS = ("bandwidth_grid", "folds", "random_state")


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"params": {"input": "embed"}}})
        >>> required_model_outputs(ev)["test"]
        ('y_prob', 'embed')
        >>> required_model_outputs(SimpleNamespace(params={"method": {}}))["test"]
        ('y_prob',)
    """
    fields = {"calibration": ("y_prob",), "test": ("y_prob",)}
    if evaluation.params["method"].get("params", {}).get("input") == "embed":
        fields["calibration"] += ("embed",)
        fields["test"] += ("embed",)
    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate and score CoDrug on the declared calibration and test splits.

    The densities use the model's class probabilities by default (``input="logit"``)
    and its embeddings with ``input="embed"``. The unlabelled test inputs fit the test
    density before prediction (the protocol's ``order`` is ``dataset`` and
    ``feedback`` is ``none``); each test point's own features set its own threshold.
    The cross-validated bandwidths do not depend on the level, so they are computed
    once for all levels that share the same inputs.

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

    predictor = params["method"]["class"](model, **method_params)
    rows = None
    if method_params.get("input") == "embed":
        cal = _extract_embeddings(model, splits["calibration"], batch_size)
        test = _extract_embeddings(model, splits["test"], batch_size)
        rows = _RowEmbeddings(test, model.label_keys[0])
    else:
        cal = predictor._logits(
            prepare_numpy_dataset(model, splits["calibration"], ["y_prob"])["y_prob"]
        )
        test = predictor._logits(
            prepare_numpy_dataset(model, splits["test"], ["y_prob"])["y_prob"]
        )
    settings = {k: method_params[k] for k in _SETTINGS if k in method_params}
    grid = settings.get("bandwidth_grid")
    settings["bandwidth_grid"] = None if grid is None else [float(h) for h in grid]

    def bandwidth(features):
        return solve_once(
            cache_path(cache_dir, "codrug", settings, features),
            lambda: gpu_or_cpu(
                lambda name: select_bandwidth(
                    features,
                    settings["bandwidth_grid"],
                    settings.get("folds", 10),
                    settings.get("random_state"),
                    name,
                ),
                device,
            ),
            device,
        )

    predictor.calibrate(
        splits["calibration"],
        test_dataset=splits["test"],
        cal_embeddings=cal if rows is not None else None,
        test_embeddings=test if rows is not None else None,
        bandwidths=(bandwidth(cal), bandwidth(test)),
    )
    predictor.eval()
    predictions = predict_classification_sets(
        predictor, model, splits["test"], batch_size, extra_inputs=rows
    )
    if rows is not None:
        rows.finish()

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
