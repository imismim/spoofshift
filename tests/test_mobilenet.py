"""Tests for spoofshift.models.mobilenet without downloading weights."""

from __future__ import annotations

import pytest
import torch

from spoofshift.models import mobilenet as mn

COMMON = {"backbone": {"arch": "mobilenet_v2", "weights": None, "dropout": 0.2}}


def test_forward_returns_one_logit_per_image() -> None:
    """A batch of crops gives a (B,) logit and no map."""
    model = mn.build_model(COMMON, {"name": "M2", "aux_target": None}).eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert set(out) == {"logit"}
    assert out["logit"].shape == (2,)


def test_head_is_binary_with_dropout() -> None:
    """The head is dropout followed by a 1280 -> 1 linear layer."""
    model = mn.MobileNetPAD(None, 0.3)
    assert isinstance(model.head[0], torch.nn.Dropout)
    assert model.head[0].p == 0.3
    assert (model.head[1].in_features, model.head[1].out_features) == (1280, 1)


def test_build_model_rejects_unknown_settings() -> None:
    """Other backbones and auxiliary targets are not built by this module yet."""
    with pytest.raises(ValueError):
        mn.build_model({"backbone": {**COMMON["backbone"], "arch": "resnet18"}}, {})
    with pytest.raises(ValueError):
        mn.build_model(COMMON, {"aux_target": "binary_map"})
