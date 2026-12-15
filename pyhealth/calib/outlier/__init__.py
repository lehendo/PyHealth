"""Conformal outlier detection with false discovery rate control."""

from pyhealth.calib.outlier.conformal import (
    PROCEDURES,
    benjamini_hochberg,
    bonferroni,
    conformal_pvalues,
    pointwise,
    reject,
)
from pyhealth.calib.outlier.detector import ConformalOutlierDetector
from pyhealth.calib.outlier.scores import SCORES, OutlierScorer, make_scorer

__all__ = [
    "ConformalOutlierDetector",
    "OutlierScorer",
    "PROCEDURES",
    "SCORES",
    "benjamini_hochberg",
    "bonferroni",
    "conformal_pvalues",
    "make_scorer",
    "pointwise",
    "reject",
]
