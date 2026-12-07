"""
Kernel mean matching (KMM) importance weights for covariate shift.

Paper:

    Huang, Jiayuan, Arthur Gretton, Karsten Borgwardt, Bernhard Schölkopf, and
    Alex J. Smola. "Correcting Sample Selection Bias by Unlabeled Data."
    Advances in Neural Information Processing Systems 19 (2006).
"""

from typing import Optional

import numpy as np

__all__ = ["kmm_weights"]


def kmm_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    *,
    bandwidth: Optional[float] = None,
    B: float = 1000.0,
    eps: Optional[float] = None,
    max_iter: int = 5000,
    tol: float = 1e-7,
) -> np.ndarray:
    """Weights that make the calibration sample's kernel mean match the test sample's.

    Solves, with a Gaussian kernel ``k``, ``n`` calibration and ``m`` test points::

        minimize    1/2 w' K w - kappa' w
        subject to  0 <= w_i <= B,  |sum(w) - n| <= n * eps

    where ``K_ij = k(x_i, x_j)`` and ``kappa_i = (n / m) * sum_j k(x_i, z_j)``. The
    weights estimate ``p_test(x) / p_cal(x)`` at the calibration points without
    estimating either density. Pass them to
    :meth:`CovariateLabel.calibrate` as ``cal_weights``. KMM gives no weight for a
    new point, so ``CovariateLabel`` then uses the mean calibration weight for the
    test point, an approximation to weighted conformal prediction.

    The kernel matrix has ``n * n`` entries, so memory grows with the square of the
    calibration size.

    Args:
        cal_embeddings: Calibration points, shape ``(n, d)``.
        test_embeddings: Test points, shape ``(m, d)``.
        bandwidth: Gaussian kernel width. Default: the median distance between
            points of the two samples (computed on at most 2000 of them).
        B: Largest weight allowed.
        eps: How far the mean weight may be from 1. Default ``(sqrt(n) - 1) / sqrt(n)``.
        max_iter: Iteration limit of the projected gradient solver.
        tol: Stop when no weight moves by more than this.

    Returns:
        Weights of shape ``(n,)``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.covariate import kmm_weights
        >>> rng = np.random.default_rng(0)
        >>> cal, test = rng.normal(0, 1, (200, 1)), rng.normal(1, 1, (200, 1))
        >>> weights = kmm_weights(cal, test)
        >>> bool(np.average(cal[:, 0], weights=weights) > 0.6)
        True
    """
    x = np.asarray(cal_embeddings, dtype=np.float64)
    z = np.asarray(test_embeddings, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or not len(x) or not len(z):
        raise ValueError("embeddings must be nonempty (n, d) arrays with the same d")
    if not (np.isfinite(x).all() and np.isfinite(z).all()):
        raise ValueError("embeddings must be finite")
    n = len(x)
    if bandwidth is None:
        bandwidth = _median_distance(np.concatenate([x, z]))
    if not bandwidth > 0:
        raise ValueError("bandwidth must be positive")
    if eps is None:
        eps = (np.sqrt(n) - 1) / np.sqrt(n)
    low, high = n * (1 - eps), n * (1 + eps)
    if eps < 0 or not B > 0 or n * B < low:
        raise ValueError("need eps >= 0 and B large enough for the mean weight to reach 1 - eps")

    kernel = _gaussian(x, x, bandwidth)
    kappa = np.zeros(n)
    for start in range(0, len(z), 4096):
        kappa += _gaussian(x, z[start : start + 4096], bandwidth).sum(axis=1)
    kappa *= n / len(z)

    # accelerated projected gradient; the largest row sum bounds the top eigenvalue
    step = 1.0 / kernel.sum(axis=1).max()
    weights = _project(np.ones(n), B, low, high)
    point, momentum = weights, 1.0
    for _ in range(max_iter):
        update = _project(point - step * (kernel @ point - kappa), B, low, high)
        change = update - weights
        if np.dot(point - update, change) > 0:  # restart the momentum
            momentum = 1.0
        following = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        point = update + (momentum - 1) / following * change
        weights, momentum = update, following
        if np.abs(change).max() < tol:
            break
    return weights


def _gaussian(a, b, bandwidth):
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-np.maximum(squared, 0) / (2 * bandwidth**2))


def _median_distance(points, limit=2000):
    if len(points) > limit:
        points = points[np.random.default_rng(0).choice(len(points), limit, replace=False)]
    squared = (points**2).sum(1)[:, None] + (points**2).sum(1)[None, :] - 2 * points @ points.T
    median = np.sqrt(np.median(np.maximum(squared, 0)[np.triu_indices(len(points), 1)]))
    return float(median) if median > 0 else 1.0


def _project(v, upper, low, high):
    """Closest point to ``v`` with entries in [0, upper] and sum in [low, high]."""
    clipped = np.clip(v, 0, upper)
    total = clipped.sum()
    if low <= total <= high:
        return clipped
    target = low if total < low else high
    # the clipped sum of v - shift falls as the shift grows
    left, right = v.min() - upper, v.max()
    for _ in range(100):
        middle = (left + right) / 2
        if np.clip(v - middle, 0, upper).sum() > target:
            left = middle
        else:
            right = middle
    return np.clip(v - (left + right) / 2, 0, upper)
