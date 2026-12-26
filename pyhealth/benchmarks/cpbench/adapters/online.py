"""Online evaluation: predict each test sample, then reveal its label."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.scenarios import patient_groups
from pyhealth.benchmarks.cpbench.shared.classification import (
    BATCH_PREFIX,
    encode_binary_labels,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.utils import binary_to_two_columns

from .regression import interval_metrics, original_units


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> plain = SimpleNamespace(params={"method": {"options": {}}})
        >>> required_model_outputs(plain)
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
    """
    outputs = {"calibration": ("y_prob",), "test": ("y_prob",)}
    field = _order_field(evaluation.params["method"].get("options", {}).get("order_by"))
    if field is not None:
        outputs["test"] += (BATCH_PREFIX + field,)

    return outputs


def _order_field(order_by):
    """The sample field an ``order_by`` option needs, or None without one."""
    if order_by is None:
        return None
    if isinstance(order_by, str) and order_by:
        return order_by
    if isinstance(order_by, Mapping) and set(order_by) == {"dataset", "axis"}:
        return "patient_id"
    raise ValueError(
        "method.options.order_by must be a sample field name or "
        "{dataset: <registry name>, axis: <shift axis>}"
    )


def _stream_order(order_by, values):
    """Positions of the test rows in stream order (stable within equal keys)."""
    values = [v.item() if hasattr(v, "item") else v for v in values]
    if not isinstance(order_by, str):
        groups = patient_groups(order_by["dataset"], order_by["axis"])
        missing = sorted({str(v) for v in values} - set(groups))
        if missing:
            raise ValueError(
                f"{len(missing)} test patients have no {order_by['axis']} group"
            )
        values = [groups[str(v)] for v in values]

    # None, empty text and NaN (which differs from itself) have no place in time
    absent = sum(v is None or v == "" or v != v for v in values)  # noqa: PLR0124 - true only for NaN, any type
    if absent:
        raise ValueError(f"{absent} test samples have no value to order by")

    keys = [str(v) for v in values]
    if all(_is_number(k) for k in keys):
        keys = [float(k) for k in keys]

    return np.argsort(np.asarray(keys), kind="stable")


def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate an online method and score its predictions on the test stream.

    The test part is processed in dataset order and each label is given to the method
    after its own prediction (``protocol.feedback`` must be ``"immediate"``). Dataset
    order is not necessarily time order.

    ``method.options.order_by`` sorts the stream: a sample field name, or
    ``{dataset, axis}`` to order patients by one of the dataset registry's shift axes
    (MIMIC-IV's anchor-year period, eICU's hospital). De-identified EHR dates cannot
    be compared across patients, so such an axis is often the only real order. Equal
    keys keep dataset order. ``method.options`` also accepts ``calibration_kwargs``.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs", "order_by"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="immediate")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )
    if model.mode not in ("multiclass", "binary", "regression"):
        raise ValueError("online methods need a multiclass, binary or regression model")

    regression = model.mode == "regression"
    vocabulary = None if regression else validate_label_encodings(model, splits)
    label_key = model.label_keys[0]
    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], **(options.get("calibration_kwargs") or {}))
    predictor.eval()

    def predict_batch(batch):
        arguments = {key: batch[key] for key in model.feature_keys}
        arguments[label_key] = batch[label_key]  # feedback, used after each prediction
        with torch.no_grad():
            out = predictor(**arguments)
        truth = torch.as_tensor(batch[label_key]).cpu().numpy()
        probabilities = out["y_prob"].detach().cpu().numpy()
        if regression:
            return {
                "y_true": truth.reshape(-1),
                "y_prob": probabilities.reshape(-1),
                "y_interval": out["y_interval"].detach().cpu().numpy(),
            }
        if model.mode == "binary":
            truth = encode_binary_labels(truth)
            probabilities = binary_to_two_columns(probabilities)
        return {
            "y_true": truth,
            "y_prob": probabilities,
            "y_predset": out["y_predset"].detach().cpu().numpy(),
        }

    test, order = splits["test"], None
    order_by = options.get("order_by")
    if order_by is not None:
        field = _order_field(order_by)
        if getattr(model, "predictions", None) is not None:  # cached outputs
            values = model.predictions["test"][BATCH_PREFIX + field].tolist()
        else:
            values = [test[i][field] for i in range(len(test))]
        order = _stream_order(order_by, values)

    predictions = collect_predictions(
        test, params["protocol"].get("batch_size", 32), predict_batch, order=order
    )
    cached_outputs = getattr(model, "predictions_path", None)

    if regression:
        predictions = original_units(model, label_key, predictions)
        metrics = interval_metrics(
            predictions["y_true"],
            predictions["y_prob"],
            predictions["y_interval"],
            list(params["metrics"]),
        )
        result = Result("success", metrics, {})
    else:
        validate_multiclass_predictions(predictions, len(vocabulary))
        result = score_multiclass_predictions(
            predictions,
            params["metrics"],
            vocabulary,
            alpha=params["method"].get("params", {}).get("alpha"),
        )

    metadata = {**result.metadata, "final_alpha": float(predictor.alpha_t)}
    if cached_outputs is not None:
        metadata["model_predictions"] = str(cached_outputs)
    result = replace(result, metadata=metadata)

    if order is not None:
        predictions["stream_position_row"] = order

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
