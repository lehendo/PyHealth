"""Subgroup reliability of prediction sets: coverage within each group, and the worst one.

Marginal coverage can hold while a subgroup (a site, a sex, an age band, a rare class)
is badly under-covered. These metrics make that visible for any method: the
miscoverage of every group, the worst group's, and the gap between the best and worst.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def subgroup_summary(
    y_true: np.ndarray, y_predset: np.ndarray, groups: np.ndarray
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Miscoverage within each group of test rows.

    Args:
        y_true: Encoded class of each test row, shape (N,).
        y_predset: Class membership mask of each row's prediction set, shape (N, K).
        groups: Group of each row, shape (N,); any hashable values.

    Returns:
        ``(metrics, details)``. ``metrics`` holds ``worst_subgroup_miscoverage`` (the
        largest group miscoverage), ``subgroup_miscoverage_gap`` (largest minus
        smallest), ``n_subgroups`` and ``smallest_subgroup_size``. ``details`` maps
        each group (as a string) to its ``subgroup_miscoverage`` and ``subgroup_size``.

    Raises:
        ValueError: If the arrays disagree in length, a label is outside the sets'
            columns, or there are no rows.

    Examples:
        >>> y = np.array([0, 1, 0, 1])
        >>> sets = np.array([[1, 0], [1, 0], [1, 1], [0, 1]], dtype=bool)
        >>> metrics, details = subgroup_summary(y, sets, np.array(["a", "a", "b", "b"]))
        >>> metrics["worst_subgroup_miscoverage"], details["subgroup_miscoverage"]["b"]
        (0.5, 0.0)
    """
    y_true = np.asarray(y_true)
    y_predset = np.asarray(y_predset).astype(bool)
    groups = np.asarray(groups)
    if y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array")
    if y_predset.ndim != 2 or len(y_predset) != len(y_true) or len(groups) != len(y_true):
        raise ValueError("y_true, y_predset and groups must have one row per test sample")
    if y_true.min() < 0 or y_true.max() >= y_predset.shape[1]:
        raise ValueError("y_true holds a class outside the prediction-set columns")

    covered = y_predset[np.arange(len(y_true)), y_true.astype(int)]
    miscoverage: Dict[str, float] = {}
    sizes: Dict[str, int] = {}
    for group in np.unique(groups):
        mask = groups == group
        key = str(group)
        miscoverage[key] = float(1.0 - covered[mask].mean())
        sizes[key] = int(mask.sum())
    values = list(miscoverage.values())
    metrics = {
        "worst_subgroup_miscoverage": max(values),
        "subgroup_miscoverage_gap": max(values) - min(values),
        "n_subgroups": float(len(values)),
        "smallest_subgroup_size": float(min(sizes.values())),
    }
    return metrics, {"subgroup_miscoverage": miscoverage, "subgroup_size": sizes}
