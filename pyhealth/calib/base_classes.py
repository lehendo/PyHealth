import functools
from abc import ABC
from typing import Dict

import torch

from pyhealth.calib.randomness import RowStream


class PostHocCalibrator(ABC, torch.nn.Module):
    def __init__(self, model, **kwargs) -> None:
        super().__init__()
        self.model = model

    def calibrate(self, cal_dataset):
        ...

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        ...


    def to(self, device):
        super().to(device)
        self.device = device
        return self


class SetPredictor(ABC, torch.nn.Module):
    """Base class of prediction-set constructors.

    Randomized scores (APS) draw from a :class:`~pyhealth.calib.randomness.
    RowStream` stored as ``self.rng``. Two hooks make results reproducible
    without any cooperation from subclasses or from the evaluation harness:

    * every subclass's ``calibrate`` first rewinds the ``"cal"`` stream, so
      calibrating the same data twice gives the same thresholds;
    * ``eval()`` rewinds the ``"inf"`` stream, so each inference pass over the
      data in the same order gives the same sets, whatever the batch size.
      Call :meth:`reset_randomness` to rewind explicitly.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        calibrate = cls.__dict__.get("calibrate")
        if calibrate is None or getattr(calibrate, "_rewinds_rng", False):
            return

        @functools.wraps(calibrate)
        def rewinding_calibrate(self, *args, **kw):
            stream = self._row_stream()
            if stream is not None:
                stream.reset("cal")
            return calibrate(self, *args, **kw)

        rewinding_calibrate._rewinds_rng = True
        cls.calibrate = rewinding_calibrate

    def __init__(self, model, **kwargs) -> None:
        super().__init__()
        self.model = model

    def _row_stream(self):
        for name in ("rng", "_rng"):
            stream = getattr(self, name, None)
            if isinstance(stream, RowStream):
                return stream
        return None

    def reset_randomness(self) -> None:
        """Rewind the calibration and inference random streams."""
        stream = self._row_stream()
        if stream is not None:
            stream.reset()

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:
            stream = self._row_stream()
            if stream is not None:
                stream.reset("inf")
        return self

    def calibrate(self, cal_dataset):
        ...

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        ...

    def to(self, device):
        super().to(device)
        self.device = device
        return self