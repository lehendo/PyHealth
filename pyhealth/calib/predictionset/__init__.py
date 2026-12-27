"""Prediction set construction methods"""

from pyhealth.calib.predictionset.aci import AdaptiveConformalInference
from pyhealth.calib.predictionset.base_conformal import BaseConformal
from pyhealth.calib.predictionset.calibrated_mass import CalibratedMassSet
from pyhealth.calib.predictionset.cluster import ClusterLabel, NeighborhoodLabel
from pyhealth.calib.predictionset.covariate import CoDrug, CovariateLabel, KMMCP
from pyhealth.calib.predictionset.crc import ConformalRiskControl
from pyhealth.calib.predictionset.ddi_risk import LearnThenTestDDI
from pyhealth.calib.predictionset.deep_ensemble import DeepEnsemble
from pyhealth.calib.predictionset.favmac import FavMac
from pyhealth.calib.predictionset.group_conditional import GroupConditionalConformal
from pyhealth.calib.predictionset.label import LABEL
from pyhealth.calib.predictionset.label_shift import LabelShift, bbse, em
from pyhealth.calib.predictionset.ltt import LearnThenTest
from pyhealth.calib.predictionset.ordinal import OrdinalAPS
from pyhealth.calib.predictionset.rc3p import RC3P
from pyhealth.calib.predictionset.sanity import (
    FixedThreshold,
    FixedTopK,
    FullSet,
    TrivialRandomized,
)
from pyhealth.calib.predictionset.scrib import SCRIB

__all__ = [
    "DeepEnsemble",
    "MCDropout",
    "CalibratedMassSet",
    "AdaptiveConformalInference",
    "LABEL",
    "RC3P",
    "SCRIB",
    "BaseConformal",
    "ClusterLabel",
    "ConformalRiskControl",
    "CoDrug",
    "CovariateLabel",
    "KMMCP",
    "FavMac",
    "FixedThreshold",
    "FixedTopK",
    "FullSet",
    "GroupConditionalConformal",
    "LabelShift",
    "LearnThenTest",
    "NeighborhoodLabel",
    "TrivialRandomized",
    "bbse",
    "em",
]
from .pac_conformal import PACConformal as PACConformal  # noqa: E402
from .rlcp import RLCP as RLCP  # noqa: E402
from .conditional_calibration import ConditionalCalibration as ConditionalCalibration  # noqa: E402
from .online_adaptive import AgACI as AgACI, ConformalPID as ConformalPID, DynamicallyTunedACI as DynamicallyTunedACI  # noqa: E402
from .sequential_intervals import NexCP as NexCP, SPCI as SPCI
from .selective import SelectiveLTT as SelectiveLTT  # noqa: E402
from .competing_risks import CauseSetConformal  # noqa: E402
from .mc_dropout import MCDropout as MCDropout  # noqa: E402
from .mask_dilation import ConformalMaskDilation as ConformalMaskDilation  # noqa: E402
__all__.append("ConformalMaskDilation")
