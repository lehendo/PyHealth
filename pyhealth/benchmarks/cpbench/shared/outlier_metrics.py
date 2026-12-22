"""Metrics of an outlier-detection run, from the true outlier flags, the scores, the p-values and the rejections.

- ``false_discovery_rate``: the share of rejected test points that are inliers (0 when nothing is rejected): the
  false discovery proportion of this run; its average over runs estimates the false discovery rate.
- ``power``: the share of outliers rejected.
- ``inlier_rejection_rate``: the share of inliers rejected (the per-point false positive rate).
- ``n_rejected``: how many test points were rejected.
- ``outlier_auroc``: how well the score alone separates outliers from inliers (threshold-free; the quality of the
  score, not of the test).
- ``pvalue_uniformity``: the largest gap between the inliers' p-values and the uniform distribution on
  ``{1/(n+1), ..., 1}`` (Kolmogorov-Smirnov distance); small when the p-values are valid and sharp.
- ``n_calibration``, ``n_inliers``, ``n_outliers``: the sizes of the run.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

__all__ = ["OUTLIER_METRICS", "outlier_metrics"]

OUTLIER_METRICS = (
    "false_discovery_rate",
    "power",
    "inlier_rejection_rate",
    "n_rejected",
    "outlier_auroc",
    "pvalue_uniformity",
    "n_calibration",
    "n_inliers",
    "n_outliers",
)


def outlier_metrics(is_outlier, scores, p_values, rejected, names, n_calibration):
    """Compute the named metrics.

    Examples:
        >>> m = outlier_metrics([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.3], [0.9, 0.5, 0.05, 0.4],
        ...                     [False, False, True, False], ["false_discovery_rate", "power"], 99)
        >>> m["false_discovery_rate"], m["power"]
        (0.0, 0.5)
    """
    unknown = set(names) - set(OUTLIER_METRICS)
    if unknown:
        raise ValueError(f"unknown outlier metrics: {sorted(unknown)}")
    outlier = np.asarray(is_outlier).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    p = np.asarray(p_values, dtype=np.float64)
    rejected = np.asarray(rejected).astype(bool)
    inlier = ~outlier

    def auroc():
        if outlier.all() or inlier.all():
            return float("nan")
        return roc_auc_score(outlier, scores)

    def uniformity():
        if not inlier.any():
            return float("nan")
        grid = np.arange(1, n_calibration + 2) / (n_calibration + 1.0)
        empirical = np.searchsorted(np.sort(p[inlier]), grid, side="right") / inlier.sum()
        return float(np.abs(empirical - grid).max())

    values = {
        "false_discovery_rate": lambda: (rejected & inlier).sum() / max(rejected.sum(), 1),
        "power": lambda: (rejected & outlier).sum() / outlier.sum() if outlier.any() else float("nan"),
        "inlier_rejection_rate": lambda: (rejected & inlier).sum() / inlier.sum() if inlier.any() else float("nan"),
        "n_rejected": lambda: rejected.sum(),
        "outlier_auroc": auroc,
        "pvalue_uniformity": uniformity,
        "n_calibration": lambda: n_calibration,
        "n_inliers": lambda: inlier.sum(),
        "n_outliers": lambda: outlier.sum(),
    }
    return {name: float(values[name]()) for name in names}
