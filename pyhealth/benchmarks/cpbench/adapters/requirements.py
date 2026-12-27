"""What each CP method works with, so an incompatible choice fails before training.

One :class:`Requirement` per entry of :data:`~pyhealth.benchmarks.cpbench.adapters.ADAPTERS`;
a test keeps the two in step, so a new method cannot be added without saying here
which tasks it applies to.

Examples:
    >>> from pyhealth.calib.predictionset import LABEL
    >>> REQUIREMENTS[LABEL].kinds
    ('binary', 'multiclass')
"""

from __future__ import annotations

from dataclasses import dataclass

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.generation import ConformalLanguageModeling
from pyhealth.calib.outlier import ConformalOutlierDetector
from pyhealth.calib.predictioninterval import (
    DRCOSARC,
    ConformalForecastIntervals,
    ConformalizedQuantileRegressor,
    ConformalizedSurvivalDistribution,
    CVPlus,
    EnbPI,
    GaussianResidualInterval,
    GeneralCensoringCSA,
    JackknifePlusAfterBootstrap,
    MCDropoutInterval,
    NormalizedResidualRegressor,
    SplitConformalRegressor,
    UncorrectedResidualQuantile,
)
from pyhealth.calib.predictionset import (
    KMMCP,
    LABEL,
    RC3P,
    RLCP,
    SCRIB,
    SPCI,
    AdaptiveConformalInference,
    AgACI,
    BaseConformal,
    CalibratedMassSet,
    CauseSetConformal,
    ClusterLabel,
    CoDrug,
    ConditionalCalibration,
    ConformalMaskDilation,
    ConformalPID,
    ConformalRiskControl,
    CovariateLabel,
    DeepEnsemble,
    DynamicallyTunedACI,
    FavMac,
    FixedThreshold,
    FixedTopK,
    FullSet,
    GroupConditionalConformal,
    LabelShift,
    LearnThenTest,
    LearnThenTestDDI,
    MCDropout,
    NeighborhoodLabel,
    NexCP,
    OrdinalAPS,
    PACConformal,
    SelectiveLTT,
    TrivialRandomized,
)

__all__ = [
    "KIND_METRICS", "REQUIREMENTS", "Requirement", "default_metrics", "supported_kinds",
    "task_kind",
]

CLASSIFICATION = ("binary", "multiclass")
REGRESSION = ("regression",)

#: Metrics reported when none are named, by kind of task.
KIND_METRICS = {
    "binary": (
        "accuracy", "miscoverage_overall_ps", "miscoverage_ps", "set_size", "empty_rate",
        "singleton_rate", "worst_class_coverage", "class_coverage_gap",
        "size_stratified_coverage_violation",
    ),
    "multilabel": ("false_negative_rate", "false_discovery_rate", "empty_rate", "set_size"),
    "regression": ("miscoverage_overall_ps", "interval_width", "median_interval_width", "mae"),
    "survival": (
        "miscoverage_lower", "miscoverage_upper", "miscoverage_ipcw", "mean_lower_bound",
        "median_lower_bound",
    ),
    "forecast": ("coverage", "joint_coverage", "interval_width", "unbounded_rate", "mae"),
    "generation": (
        "miscoverage_overall_ps", "set_size", "samples_drawn", "abstention_rate",
        "any_admissible_rate",
    ),
    "segmentation": (
        "false_negative_rate", "false_discovery_rate", "miscoverage_overall_ps", "empty_rate",
        "set_size", "predicted_fraction",
    ),
}
KIND_METRICS["multiclass"] = KIND_METRICS["binary"]


@dataclass(frozen=True)
class Requirement:
    """What one method needs.

    Attributes:
        kinds: Kinds of task it applies to, as :func:`task_kind` names them.
        embeddings: Whether the model must return embeddings (``embed=True``).
        sampler: Whether the model must generate sequences (``sample_next_visit``).
        metrics: Its default metrics, when they are not those of the kind of task.

    Examples:
        >>> Requirement(("regression",)).embeddings
        False
    """

    kinds: tuple[str, ...]
    embeddings: bool = False
    sampler: bool = False
    metrics: tuple[str, ...] | None = None


def _each(requirement, *methods):
    return dict.fromkeys(methods, requirement)


REQUIREMENTS = {
    **_each(
        Requirement(CLASSIFICATION),
        BaseConformal, SelectiveLTT, PACConformal, ConditionalCalibration, LABEL, RC3P,
        SCRIB, LabelShift, FullSet, CalibratedMassSet, FixedTopK, OrdinalAPS,
        TrivialRandomized, GroupConditionalConformal, MCDropout, DeepEnsemble,
    ),
    **_each(
        Requirement(CLASSIFICATION, embeddings=True),
        NeighborhoodLabel, RLCP, ClusterLabel, CovariateLabel, CoDrug, KMMCP,
    ),
    **_each(
        Requirement(CLASSIFICATION + REGRESSION),
        AdaptiveConformalInference, DynamicallyTunedACI, ConformalPID,
    ),
    **_each(
        Requirement(REGRESSION),
        AgACI, NexCP, SPCI, SplitConformalRegressor, GaussianResidualInterval,
        UncorrectedResidualQuantile, EnbPI, CVPlus, JackknifePlusAfterBootstrap,
        MCDropoutInterval,
    ),
    **_each(
        Requirement(REGRESSION, embeddings=True),
        NormalizedResidualRegressor, ConformalizedQuantileRegressor,
    ),
    **_each(Requirement(("multilabel", "segmentation")), ConformalRiskControl, LearnThenTest, FixedThreshold),
    **_each(Requirement(("multilabel",)), LearnThenTestDDI, FavMac),
    ConformalMaskDilation: Requirement(("segmentation",)),
    **_each(
        Requirement(("survival",)),
        ConformalizedSurvivalDistribution, DRCOSARC, GeneralCensoringCSA,
    ),
    CauseSetConformal: Requirement(
        ("survival",),
        metrics=("coverage_ipcw", "coverage_complete", "mean_set_size", "empty_rate", "full_rate"),
    ),
    ConformalForecastIntervals: Requirement(("forecast",)),
    ConformalOutlierDetector: Requirement(
        CLASSIFICATION,
        metrics=("false_discovery_rate", "power", "inlier_rejection_rate", "n_rejected"),
    ),
    ConformalLanguageModeling: Requirement(("generation",), sampler=True),
}

def supported_kinds(method_class) -> tuple[str, ...]:
    """The kinds of task a method applies to in this version of PyHealth.

    A set predictor that replaces ``forward()`` cannot take binary models (see
    :class:`~pyhealth.calib.base_classes.SetPredictor`, whose rule this follows),
    so it gains them as soon as it implements ``_predict()`` instead.

    Examples:
        >>> from pyhealth.calib.predictionset import LABEL
        >>> supported_kinds(LABEL)
        ('binary', 'multiclass')
    """
    kinds = REQUIREMENTS[method_class].kinds
    if issubclass(method_class, SetPredictor) and method_class.forward is not SetPredictor.forward:
        return tuple(kind for kind in kinds if kind != "binary")
    return kinds


_LABELS = {
    "binary": "binary",
    "multiclass": "multiclass",
    "multilabel": "multilabel",
    "regression": "regression",
    "BinaryLabelProcessor": "binary",
    "MultiClassLabelProcessor": "multiclass",
    "MultiLabelProcessor": "multilabel",
    "RegressionLabelProcessor": "regression",
    # one label per time step: no CPBench method covers these yet
    "timeseries_binary": "per-time-step binary",
    "timeseries_regression": "per-time-step regression",
}


def task_kind(task) -> str | None:
    """The kind of prediction a task asks for, or None if its schema does not say.

    Args:
        task: A task class, task instance or sample dataset; anything with
            ``output_schema``.

    Returns:
        ``binary``, ``multiclass``, ``multilabel``, ``regression``, ``survival``,
        ``segmentation``, ``forecast``, ``generation``, a per-time-step kind that no
        method covers, or None (some tasks only know their outputs once built).

    Examples:
        >>> from pyhealth.tasks import MortalityPredictionMIMIC3
        >>> task_kind(MortalityPredictionMIMIC3)
        'binary'
    """
    schema = getattr(task, "output_schema", None)
    if not isinstance(schema, dict):
        return None
    if not schema:
        name = str(getattr(task, "task_name", ""))
        return "generation" if name.startswith("ehr_") and "generation" in name else None
    if "event" in schema and {"duration", "time"} & set(schema):
        return "survival"
    if set(schema) == {"mask"}:
        return "segmentation"
    if set(schema) == {"y"}:
        return "forecast"
    if len(schema) != 1:
        return None
    value = next(iter(schema.values()))
    if isinstance(value, tuple):
        value = value[0]
    return _LABELS.get(value if isinstance(value, str) else getattr(value, "__name__", ""))


def default_metrics(method_class, kind: str) -> tuple[str, ...]:
    """The metrics reported for a method on a kind of task when none are named.

    Examples:
        >>> from pyhealth.calib.predictionset import LABEL
        >>> default_metrics(LABEL, "binary")[:2]
        ('accuracy', 'miscoverage_overall_ps')
    """
    requirement = REQUIREMENTS.get(method_class)
    if requirement is not None and requirement.metrics is not None:
        return requirement.metrics
    return KIND_METRICS[kind]
