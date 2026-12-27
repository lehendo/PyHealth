"""Select the evaluation procedure for each explicitly supported method."""

from functools import partial
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.subgroups import run_with_subgroups
from pyhealth.benchmarks.cpbench.shared.worst_slab import run_with_worst_slab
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
    ConformalMaskDilation,
    DeepEnsemble,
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
    ConformalPID,
    ConformalRiskControl,
    CovariateLabel,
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

from . import (
    anomaly,
    cluster_label,
    codrug,
    competing_risks,
    covariate_label,
    enbpi,
    favmac,
    fixed_calibration,
    forecast,
    generation,
    group_conditional,
    jackknife,
    kmm_cp,
    deep_ensemble,
    mc_dropout,
    segmentation,
    multilabel,
    online,
    regression,
    survival,
)

ADAPTERS = {
    ConformalForecastIntervals: forecast,
    ConformalOutlierDetector: anomaly,
    BaseConformal: fixed_calibration,
    SelectiveLTT: fixed_calibration,
    CauseSetConformal: competing_risks,
    PACConformal: fixed_calibration,
    RLCP: fixed_calibration,
    ConditionalCalibration: fixed_calibration,
    DynamicallyTunedACI: online,
    AgACI: online,
    NexCP: online,
    SPCI: online,
    ConformalPID: online,
    LABEL: fixed_calibration,
    RC3P: fixed_calibration,
    SCRIB: fixed_calibration,
    NeighborhoodLabel: fixed_calibration,
    LabelShift: fixed_calibration,
    FullSet: fixed_calibration,
    CalibratedMassSet: fixed_calibration,
    FixedTopK: fixed_calibration,
    OrdinalAPS: fixed_calibration,
    TrivialRandomized: fixed_calibration,
    FavMac: favmac,
    ConformalRiskControl: multilabel,
    FixedThreshold: multilabel,
    LearnThenTest: multilabel,
    LearnThenTestDDI: multilabel,
    AdaptiveConformalInference: online,
    SplitConformalRegressor: regression,
    GaussianResidualInterval: regression,
    UncorrectedResidualQuantile: regression,
    NormalizedResidualRegressor: regression,
    ConformalizedQuantileRegressor: regression,
    ConformalizedSurvivalDistribution: survival,
    DRCOSARC: survival,
    EnbPI: enbpi,
    CVPlus: jackknife,
    MCDropout: mc_dropout,
    DeepEnsemble: deep_ensemble,
    ConformalMaskDilation: segmentation,
    MCDropoutInterval: mc_dropout,
    JackknifePlusAfterBootstrap: jackknife,
    ConformalLanguageModeling: generation,
    GeneralCensoringCSA: survival,
    ClusterLabel: cluster_label,
    CovariateLabel: covariate_label,
    CoDrug: codrug,
    KMMCP: kmm_cp,
    GroupConditionalConformal: group_conditional,
}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Dispatch by exact method identity, without guessing from its base classes.

    Examples:
        >>> run(Evaluation({"method": {"class": dict}}), cache_dir=None)
        Traceback (most recent call last):
            ...
        ValueError: No CPBench adapter for <class 'dict'>
    """
    method = evaluation.params["method"]["class"]

    try:
        adapter = ADAPTERS[method]

    except KeyError:
        raise ValueError(f"No CPBench adapter for {method!r}") from None

    return run_with_subgroups(
        evaluation, cache_dir, partial(run_with_worst_slab, run=adapter.run)
    )


def required_model_outputs(evaluation):
    """Return an adapter's split-to-field requirements for base-model inference.

    Requirements can be combined to collect outputs for several methods once.

    Examples:
        >>> ev = Evaluation({"method": {"class": FavMac}})
        >>> required_model_outputs(ev)
        {'calibration': ('logit',), 'test': ('logit', 'y_prob')}
    """
    method = evaluation.params["method"]["class"]

    requirement = getattr(ADAPTERS[method], "required_model_outputs", None)
    if requirement is None:
        raise NotImplementedError("adapter does not expose base-output requirements")

    return requirement(evaluation)
