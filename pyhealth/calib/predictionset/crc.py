"""
Conformal Risk Control for multilabel prediction sets.

Paper:

    Angelopoulos, Anastasios N., Stephen Bates, Adam Fisch, Lihua Lei, and Tal
    Schuster. "Conformal Risk Control." ICLR 2024.
    https://arxiv.org/abs/2208.02814
"""

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["ConformalRiskControl"]

LOSSES = ("fnr", "miscoverage")

# Weights such as 1/3 summed in floating point can land a few ulps above a budget that
# they equal in exact arithmetic.
_TOLERANCE = 1e-9


def _loss_steps(y_prob, y_true, loss):
    """Where each calibration sample's loss increases as the threshold rises.

    A set holds the labels with probability >= t. Raising t past a true label's
    probability loses that label. Returns those probabilities and the loss each one
    adds: ``1 / (number of true labels)`` for the false negative rate, and 1 at a
    sample's smallest true-label probability for miscoverage. A sample without true
    labels has loss 0 at every threshold.
    """
    positive = np.asarray(y_true) > 0.5
    probabilities = np.asarray(y_prob, dtype=np.float64)
    if loss == "fnr":
        rows, columns = np.nonzero(positive)
        weights = 1.0 / positive.sum(axis=1)[rows]
        return probabilities[rows, columns], weights
    has_positive = positive.any(axis=1)
    smallest = np.where(positive, probabilities, np.inf).min(axis=1)
    return smallest[has_positive], np.ones(int(has_positive.sum()))


def _crc_threshold(y_prob, y_true, alpha, loss):
    """The probability threshold t = 1 - lambda_hat of the paper's Eq. 4.

    With B = 1, lambda_hat = inf{lambda : (sum_i L_i(lambda) + 1) / (n + 1) <= alpha},
    so t is the largest threshold whose total calibration loss is at most
    ``alpha * (n + 1) - 1``. Returns ``-inf`` (every label) when no threshold
    satisfies it, and 1.0 (lambda = 0) when every threshold does.
    """
    budget = alpha * (len(y_prob) + 1) - 1.0
    if budget < -_TOLERANCE:
        return -np.inf
    values, weights = _loss_steps(y_prob, y_true, loss)
    order = np.argsort(values, kind="stable")
    values, total = values[order], np.cumsum(weights[order])
    over = np.nonzero(total > budget + _TOLERANCE)[0]
    if len(over) == 0:
        return 1.0
    return float(values[over[0]])


class ConformalRiskControl(SetPredictor):
    """Conformal risk control for multilabel classification.

    Prediction sets hold every label whose probability is at least a threshold, and
    the threshold is calibrated so that the expected loss on a new sample is at most
    ``alpha`` (Theorem 1 of Angelopoulos et al., for losses that only decrease as
    sets grow, when calibration and test samples are exchangeable).

    Args:
        model: A trained multilabel model.
        alpha: Target expected loss in (0, 1).
        loss: ``"fnr"`` (default), the share of a sample's true labels missing from
            its set, or ``"miscoverage"``, 1 if any true label is missing.

    Examples:
        >>> import torch
        >>> from pyhealth.calib.predictionset import ConformalRiskControl
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [
        ...     {"patient_id": f"p{i}", "x": [float(i), 1.0], "labels": [i % 3]}
        ...     for i in range(12)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"x": "tensor"}, {"labels": "multilabel"}
        ... )
        >>> predictor = ConformalRiskControl(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(cal_dataset=dataset)
        >>> 0.0 <= float(predictor.t) <= 1.0
        True
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        loss: str = "fnr",
        debug: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel":
            raise NotImplementedError("ConformalRiskControl supports multilabel models")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.loss = loss
        self.t = None

    def calibrate(self, cal_dataset: IterableDataset):
        """Choose the threshold on a calibration set.

        Args:
            cal_dataset: Calibration set.
        """
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        if len(data["y_prob"]) == 0:
            raise ValueError("calibration dataset is empty")
        threshold = _crc_threshold(data["y_prob"], data["y_true"], self.alpha, self.loss)
        self.t = torch.tensor(threshold, device=self.device, dtype=torch.float64)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset`` (a bool tensor over labels)."""
        if self.t is None:
            raise RuntimeError("ConformalRiskControl must be calibrated before forward")
        pred = self.model(**kwargs)
        pred["y_predset"] = pred["y_prob"].double() >= self.t
        return pred
