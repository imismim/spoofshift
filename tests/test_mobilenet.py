"""Tests for spoofshift.models.mobilenet without downloading weights."""

from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import pytest
import torch

from spoofshift.models import mobilenet as mn

COMMON = {"backbone": {"arch": "mobilenet_v2", "weights": None, "dropout": 0.2}}


def test_m2_forward_returns_one_logit_per_image() -> None:
    """A batch of crops gives a (B,) logit and no map."""
    model = mn.build_model(COMMON, {"name": "M2", "aux_target": None}).eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert set(out) == {"logit"}
    assert out["logit"].shape == (2,)


@pytest.mark.parametrize("aux", ["binary_map", "pseudo_depth"])
def test_m3_forward_adds_a_14x14_map(aux: str) -> None:
    """M3 models add a map in [0, 1] on the 14x14 features."""
    model = mn.build_model(COMMON, {"aux_target": aux}).eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert out["logit"].shape == (2,)
    assert out["map"].shape == (2, 1, 14, 14)
    assert out["map"].min() >= 0 and out["map"].max() <= 1


def test_m2_and_m3_share_everything_but_the_map_head() -> None:
    """Backbone and binary head have identical parameter shapes; M3 only adds map_head."""
    m2 = mn.build_model(COMMON, {"aux_target": None})
    m3 = mn.build_model(COMMON, {"aux_target": "binary_map"})
    shapes2 = {k: v.shape for k, v in m2.state_dict().items()}
    shapes3 = {k: v.shape for k, v in m3.state_dict().items()}
    extra = {k for k in shapes3 if k not in shapes2}
    assert extra and all(k.startswith("map_head.") for k in extra)
    assert all(shapes3[k] == s for k, s in shapes2.items())


def test_m2_logit_unchanged_by_map_head() -> None:
    """With equal weights, adding the map head does not change the logit."""
    torch.manual_seed(0)
    m2 = mn.build_model(COMMON, {"aux_target": None}).eval()
    m3 = mn.build_model(COMMON, {"aux_target": "binary_map"}).eval()
    m3.load_state_dict(m2.state_dict(), strict=False)
    x = torch.randn(1, 3, 224, 224)
    assert torch.allclose(m2(x)["logit"], m3(x)["logit"])


def test_head_is_binary_with_dropout() -> None:
    """The head is dropout followed by a 1280 -> 1 linear layer."""
    model = mn.MobileNetPAD(None, 0.3)
    assert isinstance(model.head[0], torch.nn.Dropout)
    assert model.head[0].p == 0.3
    assert (model.head[1].in_features, model.head[1].out_features) == (1280, 1)


def test_build_model_rejects_unknown_settings() -> None:
    """Other backbones and unknown auxiliary targets are rejected."""
    with pytest.raises(ValueError):
        mn.build_model({"backbone": {**COMMON["backbone"], "arch": "resnet18"}}, {})
    with pytest.raises(ValueError):
        mn.build_model(COMMON, {"aux_target": "segmentation"})


def test_binary_map_target_and_pickling() -> None:
    """The M3a target is filled with the label and survives pickling via partial."""
    fn = partial(mn.binary_map_target, size=8)
    restored = pickle.loads(pickle.dumps(fn))
    assert restored({"label": 1}).shape == (8, 8)
    assert np.all(restored({"label": 1}) == 1.0)
    assert np.all(fn({"label": 0}) == 0.0)
