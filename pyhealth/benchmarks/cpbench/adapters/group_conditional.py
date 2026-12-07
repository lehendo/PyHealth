"""Group-conditional calibration: one threshold per subgroup of the calibration set."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    BATCH_PREFIX,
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
from pyhealth.benchmarks.cpbench.shared.subgroups import subgroup_summary

DEFAULT_GROUP_KEY = "subgroup"


def group_key(evaluation) -> str:
    """Name of the sample field that holds each sample's group.

    Examples:
        >>> from types import SimpleNamespace
        >>> group_key(SimpleNamespace(params={"method": {"params": {"group_key": "site"}}}))
        'site'
        >>> group_key(SimpleNamespace(params={"method": {}}))
        'subgroup'
    """
    return evaluation.params["method"].get("params", {}).get(
        "group_key", DEFAULT_GROUP_KEY
    )


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    The group of every calibration and test sample is requested as a batch field,
    so cached runs can serve it without reloading the dataset.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"params": {"group_key": "site"}}})
        >>> required_model_outputs(ev)["test"]
        ('y_prob', 'batch:site')
    """
    field = BATCH_PREFIX + group_key(evaluation)

    return {"calibration": ("y_prob", field), "test": ("y_prob", field)}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate one threshold per group and score the resulting prediction sets.

    The group of each sample is read from the sample field named by the method's
    ``group_key`` parameter (default ``"subgroup"``). That field must exist on
    every sample of the task's dataset; it need not be a model feature. A missing
    field fails the evaluation. The result's metadata reports the group key, the
    calibrated threshold of every group, the marginal fallback threshold, and how
    many test rows belonged to a group never seen at calibration (these fall back
    to the marginal threshold). ``method.options`` accepts only
    ``calibration_kwargs``. Execution uses dataset order without test feedback.

    Complete example (run from the repository root)::

        from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
        from pyhealth.benchmarks import Evaluation
        from pyhealth.benchmarks.cpbench import CPBench
        from pyhealth.calib.predictionset import GroupConditionalConformal
        from pyhealth.datasets import PatientSplit
        from pyhealth.models import MLP

        evaluation = Evaluation({
            # groups=3 adds a text "group" field to every sample.
            "dataset": {
                "class": SyntheticDataset,
                "params": {"seed": 5, "mode": "multiclass", "groups": 3},
            },
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 1},
            },
            "method": {
                "class": GroupConditionalConformal,
                "params": {"alpha": 0.1, "group_key": "group", "random_state": 17},
                "options": {"calibration_kwargs": {}},
            },
            "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
            "protocol": {
                "split": {
                    "class": PatientSplit,
                    "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
                },
                "seed": 17,
                "batch_size": 16,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        })

        result = CPBench().evaluate([evaluation])[evaluation]
        assert result.status == "success", result.metadata
        print(result.metadata["group_thresholds"])

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration_kwargs = options.get("calibration_kwargs")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    require_classification_model(model)

    vocabulary = validate_label_encodings(model, splits)

    key = group_key(evaluation)
    for role in ("calibration", "test"):
        if key not in splits[role][0]:
            raise ValueError(
                f"the {role} samples have no field {key!r}; the task must keep the "
                "group field on every sample (it need not be a model feature)"
            )

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], **(calibration_kwargs or {}))

    predictor.eval()
    predictions = predict_classification_sets(
        predictor,
        model,
        splits["test"],
        params["protocol"].get("batch_size", 32),
        extra_keys=(key,),
    )
    groups = predictions.pop(BATCH_PREFIX + key)

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
        alpha=evaluation.params["method"].get("params", {}).get("alpha"),
    )
    subgroup_metrics, subgroup_details = subgroup_summary(
        predictions["y_true"], predictions["y_predset"], groups
    )
    result = replace(
        result,
        metrics={**result.metrics, **subgroup_metrics},
        metadata={
            **result.metadata,
            **subgroup_details,
            "group_key": key,
            "group_thresholds": {
                str(group): float(threshold)
                for group, threshold in predictor.q_hat.items()
            },
            "marginal_threshold": float(predictor.q_hat_marginal),
            "unseen_group_rows": int(
                sum(group not in predictor.q_hat for group in groups)
            ),
        },
    )

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions({**predictions, BATCH_PREFIX + key: groups}, path)
        result = replace(result, artifact=path)

    return result
