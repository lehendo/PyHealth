"""Metrics of conformal forecast intervals ``[windows, horizon, channels]``.

- ``coverage``: the share of observed forecast values inside their interval.
- ``coverage_min_step`` and ``coverage_last_step``: the coverage of the worst horizon step and of the last one (errors grow with the horizon).
- ``joint_coverage``: the share of windows whose every observed value (all steps and channels) is inside its interval.
- ``interval_width`` and ``interval_width_last_step``: the mean width over finite intervals, overall and at the last step.
- ``unbounded_rate``: the share of intervals of infinite width (a calibration set too small for the level).
- ``mae`` and ``mse``: the accuracy of the point forecast.
"""

from __future__ import annotations

import numpy as np

__all__ = ["FORECAST_METRICS", "forecast_metrics"]

FORECAST_METRICS = (
    "coverage", "coverage_min_step", "coverage_last_step", "joint_coverage", "interval_width",
    "interval_width_last_step", "unbounded_rate", "mae", "mse",
)


def forecast_metrics(lower, upper, forecast, truth, names):
    """Compute the named metrics.

    Examples:
        >>> lo, up = np.zeros((2, 2, 1)), np.ones((2, 2, 1))
        >>> truth = np.array([[[0.5], [0.5]], [[0.5], [2.0]]])
        >>> m = forecast_metrics(lo, up, truth, truth, ["coverage", "joint_coverage"])
        >>> m["coverage"], m["joint_coverage"]
        (0.75, 0.5)
    """
    unknown = set(names) - set(FORECAST_METRICS)
    if unknown:
        raise ValueError(f"unknown forecast metrics: {sorted(unknown)}")
    lower, upper, forecast, truth = (np.asarray(a, dtype=np.float64) for a in (lower, upper, forecast, truth))
    seen = np.isfinite(truth)
    inside = (truth >= lower) & (truth <= upper)
    width = upper - lower
    finite = np.isfinite(width)

    def per_step():
        return np.array([inside[:, h][seen[:, h]].mean() if seen[:, h].any() else np.nan for h in range(inside.shape[1])])

    def mean_width(mask):
        return float(width[mask].mean()) if mask.any() else float("nan")

    values = {
        "coverage": lambda: inside[seen].mean() if seen.any() else np.nan,
        "coverage_min_step": lambda: np.nanmin(per_step()),
        "coverage_last_step": lambda: per_step()[-1],
        "joint_coverage": lambda: np.mean(np.all(inside | ~seen, axis=(1, 2))),
        "interval_width": lambda: mean_width(finite),
        "interval_width_last_step": lambda: float(width[:, -1][finite[:, -1]].mean()) if finite[:, -1].any() else float("nan"),
        "unbounded_rate": lambda: np.mean(~finite),
        "mae": lambda: np.abs(forecast - truth)[seen].mean() if seen.any() else np.nan,
        "mse": lambda: ((forecast - truth) ** 2)[seen].mean() if seen.any() else np.nan,
    }
    return {name: float(values[name]()) for name in names}
