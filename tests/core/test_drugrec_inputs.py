"""Harness support for drug recommendation models: extra input keys and the logit of probability-only models."""

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.shared.model_outputs import (
    collect_model_predictions,
    logit_from_probability,
)


class _Model:
    feature_keys = ["conditions"]
    label_keys = ["drugs"]
    mode = "multilabel"

    def __init__(self, extra=(), returns_logit=False):
        self.extra_input_keys = extra
        self.returns_logit = returns_logit
        self.seen = None

    def __call__(self, **kwargs):
        self.seen = sorted(kwargs)
        out = {"y_prob": torch.sigmoid(kwargs["conditions"].float())}
        if self.returns_logit:
            out["logit"] = kwargs["conditions"].float()
        return out


def _samples():
    return [
        {"conditions": torch.tensor([0.0, 2.0, -3.0]), "drugs_hist": torch.tensor([1.0]), "drugs": torch.tensor([1.0, 0.0, 0.0])},
        {"conditions": torch.tensor([1.0, -1.0, 0.5]), "drugs_hist": torch.tensor([2.0]), "drugs": torch.tensor([0.0, 1.0, 0.0])},
    ]


def test_extra_input_keys_are_passed_to_the_model():
    model = _Model(extra=("drugs_hist",))
    collect_model_predictions(model, {"test": _samples()}, {"test": ("y_prob",)}, batch_size=2)
    assert model.seen == ["conditions", "drugs_hist"]


def test_models_without_extra_keys_see_only_their_features():
    model = _Model()
    collect_model_predictions(model, {"test": _samples()}, {"test": ("y_prob",)}, batch_size=2)
    assert model.seen == ["conditions"]


def test_the_logit_is_recovered_from_a_sigmoid_probability():
    model = _Model()
    out = collect_model_predictions(model, {"test": _samples()}, {"test": ("logit", "y_prob")}, batch_size=2)
    expected = np.array([[0.0, 2.0, -3.0], [1.0, -1.0, 0.5]])
    assert np.allclose(out["test"]["logit"], expected, atol=1e-5)
    assert np.allclose(1 / (1 + np.exp(-out["test"]["logit"])), out["test"]["y_prob"], atol=1e-6)


def test_a_logit_the_model_returns_is_left_alone():
    model = _Model(returns_logit=True)
    out = collect_model_predictions(model, {"test": _samples()}, {"test": ("logit",)}, batch_size=2)
    assert np.array_equal(out["test"]["logit"], np.array([[0.0, 2.0, -3.0], [1.0, -1.0, 0.5]], dtype=np.float32))


def test_extreme_probabilities_stay_finite():
    p = torch.tensor([0.0, 1.0, 0.5])
    assert torch.isfinite(logit_from_probability(p)).all()


def test_no_logit_is_invented_for_multiclass_models():
    import pytest

    class _Multiclass(_Model):
        mode = "multiclass"

    with pytest.raises(ValueError, match="does not return outputs"):
        collect_model_predictions(_Multiclass(), {"test": _samples()}, {"test": ("logit",)}, batch_size=2)


def test_gamenet_declares_its_drug_history_input():
    import inspect

    from pyhealth.models import GAMENet

    assert "extra_input_keys" in inspect.getsource(GAMENet)
