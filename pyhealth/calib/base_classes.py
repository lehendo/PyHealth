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


class _BinaryClassView(torch.nn.Module):
    """Present a binary model as two classes to prediction-set algorithms."""

    mode = "multiclass"

    def __init__(self, model):
        super().__init__()
        self.model = model

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("model"), name)

    def forward(self, **kwargs):
        from pyhealth.calib.utils import binary_to_two_columns

        output = dict(self.model(**kwargs))
        native = {"y_prob": output["y_prob"]}
        output["y_prob"] = binary_to_two_columns(output["y_prob"])
        if "y_true" in output:
            native["y_true"] = output["y_true"]
            output["y_true"] = output["y_true"].reshape(-1).long()

        output["_binary_outputs"] = native

        return output


class SetPredictor(ABC, torch.nn.Module):
    """Base for methods implementing calibrate() and _predict().

    Binary models are exposed internally as two-class models. Public forward()
    restores their original probabilities and labels after set construction.
    The predictor's mode remains the original model's mode.

    Randomized scores (APS) draw from a :class:`~pyhealth.calib.randomness.
    RowStream` stored as ``self.rng``. Two hooks make results reproducible
    without any cooperation from subclasses or from the evaluation harness:

    * every subclass's ``calibrate`` first rewinds the ``"cal"`` stream, so
      calibrating the same data twice gives the same thresholds;
    * ``eval()`` rewinds the ``"inf"`` stream, so each inference pass over the
      data in the same order gives the same sets, whatever the batch size.
      Call :meth:`reset_randomness` to rewind explicitly.

    Examples:
        >>> model = torch.nn.Linear(2, 1)
        >>> model.mode = "binary"
        >>> predictor = SetPredictor(model)
        >>> predictor.mode, predictor.model.mode
        ('binary', 'multiclass')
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
        # Tolerate models without a ``mode`` (generic nn.Modules): they are
        # used as-is, as before binary support was added.
        self.mode = getattr(model, "mode", None)
        self.model = _BinaryClassView(model) if self.mode == "binary" else model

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

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Construct prediction sets and return the model's native outputs."""
        output = self._predict(**kwargs)
        native = output.pop("_binary_outputs", None)
        if native is not None:
            output.update(native)

        return output

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def to(self, device):
        super().to(device)
        self.device = device
        return self
