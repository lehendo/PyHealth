"""Online prediction sets with learned step sizes (DtACI) and conformal PID control.

* :class:`DynamicallyTunedACI` (DtACI): Gibbs and Candes, "Conformal inference for online prediction with arbitrary distribution shifts", JMLR 2024, https://arxiv.org/abs/2208.08401.
  Several ACI experts with step sizes ``gamma_i`` run in parallel; the level used at time ``t`` is the weighted average of the experts' levels (Algorithm 2, the deterministic
  version of Algorithm 1, which the paper calls DtACI), the weights are exponentially reweighted by the pinball loss ``l(beta, theta) = alpha (beta - theta) - min(0, beta - theta)``
  with ``beta_t = sup{beta : Y_t in C_t(beta)}``, and mixed with the uniform weights (``w <- (1 - sigma) w_bar + W_bar sigma / k``). The defaults are the paper's: the grid
  ``{0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128}``, ``sigma = 1 / (2 |I|)`` and ``eta = sqrt(3 / |I|) sqrt((log(k |I|) + 2) / ((1 - alpha)^2 alpha^2))`` with ``|I| = 500``.
* :class:`ConformalPID`: Angelopoulos, Candes and Tibshirani, "Conformal PID control for time series prediction", NeurIPS 2023, https://arxiv.org/abs/2307.16895. The threshold ``q_t`` on
  the nonconformity score is a quantile tracker (Eq. 7, ``q_{t+1} = q_t + eta (err_t - alpha)``, started at the calibration quantile, ``eta = 0.1`` times the largest recent score)
  plus, optionally, an error integrator (Eq. 5): ``q_{t+1} = q^P_{t+1} + r_t(sum_{i <= t} (err_i - alpha))`` with the tangent integrator ``r_t(x) = K_I tan(x log t / (t C_sat))``
  and ``tan(x) = sign(x) infinity`` outside ``(-pi/2, pi/2)``. The scorecaster (D term) is not used, which the paper allows. Long-run coverage holds deterministically (Propositions 1-2).
"""

from __future__ import annotations

import math
from bisect import bisect_left

import numpy as np

from .aci import AdaptiveConformalInference

__all__ = ["DynamicallyTunedACI", "ConformalPID", "DTACI_GAMMAS"]

DTACI_GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)


class DynamicallyTunedACI(AdaptiveConformalInference):
    """DtACI (Gibbs and Candes 2024, Algorithm 2), see the module description.

    Args:
        model: A trained multiclass, binary or regression model.
        alpha: Target long-run miscoverage in (0, 1).
        gammas: The candidate step sizes. Default the paper's grid.
        interval: ``|I|``, the length of the local time window the guarantee is stated for; sets ``sigma`` and ``eta``. Default 500.
        sigma, eta: Override the paper's values.
        randomized: Use Algorithm 1 (draw one expert) instead of the weighted average of Algorithm 2.
        window: Keep only the most recent scores for the quantile, or all.
        seed: Seed of the draw when ``randomized``.

    Examples:
        >>> from pyhealth.calib.predictionset import DynamicallyTunedACI
        >>> DynamicallyTunedACI.__mro__[1].__name__
        'AdaptiveConformalInference'
    """

    def __init__(self, model, alpha: float, gammas=DTACI_GAMMAS, interval: int = 500, sigma: float | None = None, eta: float | None = None,
                 randomized: bool = False, window: int | None = None, seed: int = 0, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=float(max(gammas)), window=window, debug=debug, **kwargs)
        gammas = tuple(float(g) for g in gammas)
        if not gammas or min(gammas) <= 0:
            raise ValueError("gammas must be positive")
        if int(interval) < 1:
            raise ValueError("interval must be a positive integer")
        k = len(gammas)
        self.gammas = gammas
        self.sigma = float(sigma) if sigma is not None else 1.0 / (2.0 * interval)
        self.eta = float(eta) if eta is not None else math.sqrt(3.0 / interval) * math.sqrt((math.log(k * interval) + 2.0) / ((1.0 - self.alpha) ** 2 * self.alpha ** 2))
        if not 0.0 <= self.sigma <= 0.5:
            raise ValueError("sigma must be in [0, 1/2]")
        self.randomized = bool(randomized)
        self._rng = np.random.default_rng(seed)
        self.expert_alpha = None
        self.weights = None

    def reset(self):
        super().reset()
        k = len(self.gammas)
        self.expert_alpha = np.full(k, self.alpha)
        self.weights = np.ones(k)
        self._combine()

    def _combine(self):
        probabilities = self.weights / self.weights.sum()
        self.alpha_t = float(self._rng.choice(self.expert_alpha, p=probabilities)) if self.randomized else float(probabilities @ self.expert_alpha)

    def _threshold_at(self, level: float) -> float:
        if level <= 0:
            return np.inf
        if level >= 1:
            return -np.inf
        n = len(self._sorted)
        rank = int(np.ceil((1 - level) * (n + 1) - 1e-9)) - 1
        return np.inf if rank >= n else self._sorted[rank]

    def _beta(self, score: float) -> float:
        """``beta_t = sup{beta : score in C_t(beta)}`` for the split conformal sets of the current scores."""
        below = bisect_left(self._sorted, score)
        return 1.0 - below / (len(self._sorted) + 1.0)

    def _update(self, score, error):
        score = float(score)
        beta = self._beta(score)
        thresholds = np.array([self._threshold_at(a) for a in self.expert_alpha])
        errors = (score > thresholds).astype(float)                      # each expert's own miscoverage
        theta = self.expert_alpha
        loss = self.alpha * (beta - theta) - np.minimum(0.0, beta - theta)        # pinball loss of every expert
        probabilities = self.weights / self.weights.sum()
        bar = self.weights * np.exp(-self.eta * loss)
        total = bar.sum()
        self.weights = (1.0 - self.sigma) * bar + total * self.sigma / len(self.gammas)
        self.expert_alpha = self.expert_alpha + np.asarray(self.gammas) * (self.alpha - errors)
        super_scores = self._scores
        # the scores seen so far gain the new one (as in ACI)
        from bisect import insort

        if super_scores.maxlen is not None and len(super_scores) == super_scores.maxlen:
            del self._sorted[bisect_left(self._sorted, super_scores[0])]
        super_scores.append(score)
        insort(self._sorted, score)
        self._combine()


class ConformalPID(AdaptiveConformalInference):
    """Conformal PID control: quantile tracker plus optional tangent error integrator (Angelopoulos et al. 2023), see the module description.

    Args:
        model: A trained multiclass, binary or regression model.
        alpha: Target long-run miscoverage in (0, 1).
        eta_scale: The learning rate as a fraction of the largest score in the trailing window. Default 0.1 (the paper's).
        window: Trailing window of scores for that maximum. Default 500.
        integrator: ``None`` (quantile tracking only) or ``"tan"`` (Eq. 5 with the tangent integrator).
        horizon: ``T`` used for ``C_sat`` (Appendix B, a heuristic). Default 1000.
        delta: Coverage slack of ``C_sat``. Default 0.1.
        score_bound: ``K_I``, the hypothesised bound on the score magnitude. Default 1 (scores of the form ``1 - p``).

    Examples:
        >>> from pyhealth.calib.predictionset import ConformalPID
        >>> ConformalPID.__mro__[1].__name__
        'AdaptiveConformalInference'
    """

    def __init__(self, model, alpha: float, eta_scale: float = 0.1, window: int = 500, integrator: str | None = "tan", horizon: int = 1000,
                 delta: float = 0.1, score_bound: float = 1.0, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=0.005, window=None, debug=debug, **kwargs)
        if integrator not in (None, "tan"):
            raise ValueError("integrator must be None or 'tan'")
        if not float(eta_scale) > 0 or int(window) < 1 or int(horizon) < 2 or not float(delta) > 0 or not float(score_bound) > 0:
            raise ValueError("eta_scale, window, horizon, delta and score_bound must be positive (horizon at least 2)")
        self.eta_scale, self.trailing, self.integrator = float(eta_scale), int(window), integrator
        self.horizon, self.delta, self.score_bound = int(horizon), float(delta), float(score_bound)
        log_t = math.log(self.horizon)
        self.c_sat = (2.0 / math.pi) * (math.ceil(log_t * self.delta) - 1.0 / log_t)
        if self.c_sat <= 0:
            raise ValueError("delta and horizon give a non-positive C_sat; increase delta or horizon")
        self.q = None

    def reset(self):
        super().reset()
        n = len(self._sorted)
        rank = int(np.ceil((1 - self.alpha) * (n + 1) - 1e-9)) - 1
        self._q_track = float(self._sorted[min(rank, n - 1)])      # the quantile tracker starts at the calibration quantile
        self._recent = list(self._calibration_scores[-self.trailing:])
        self._error_sum = 0.0
        self._t = 0
        self.q = self._q_track

    def _integrator(self) -> float:
        if self.integrator is None or self._t < 1:
            return 0.0
        x = self._error_sum * math.log(max(self._t, 2)) / (self._t * self.c_sat)
        return self.score_bound * math.tan(x) if abs(x) < math.pi / 2 else math.copysign(np.inf, x)

    def _threshold(self):
        return self.q

    def _update(self, score, error):
        score = float(score)
        self._t += 1
        self._error_sum += float(error) - self.alpha
        self._recent.append(score)
        self._recent = self._recent[-self.trailing:]
        eta = self.eta_scale * max(self._recent)
        self._q_track = self._q_track + eta * (float(error) - self.alpha)            # Eq. 7
        self.q = self._q_track + self._integrator()                                  # Eq. 5 with the tracker as the base prediction
        self.alpha_t = self.alpha
