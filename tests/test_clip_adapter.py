"""Tests for spoofshift.models.clip_adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from spoofshift.models import clip_adapter as ca
from spoofshift.train.loop import fit, seed_everything


def test_alpha_zero_is_a_linear_probe() -> None:
    """With alpha = 0 the output is the linear classifier on the raw features."""
    torch.manual_seed(0)
    head = ca.ClipAdapterHead(16, 4, 0.0)
    f = torch.randn(3, 16)
    expected = head.classifier(f).squeeze(1)
    assert torch.allclose(head(f)["logit"], expected)


def test_alpha_mixes_adapter_and_features() -> None:
    """With alpha > 0 the classifier sees alpha * A(f) + (1 - alpha) * f."""
    torch.manual_seed(0)
    head = ca.ClipAdapterHead(16, 4, 0.3)
    f = torch.randn(3, 16)
    mixed = 0.3 * head.adapter(f) + 0.7 * f
    assert torch.allclose(head(f)["logit"], head.classifier(mixed).squeeze(1))
    assert head.adapter[0].out_features == 4


def test_alpha_out_of_range() -> None:
    """alpha must lie in [0, 1]."""
    with pytest.raises(ValueError):
        ca.ClipAdapterHead(16, 4, 1.5)


def test_feature_dataset() -> None:
    """Samples look like crop samples, with the embedding under 'image'."""
    ds = ca.FeatureDataset(np.ones((4, 8)), np.array([0, 1, 0, 1]))
    s = ds[1]
    assert (
        s["image"].shape == (8,) and s["label"].item() == 1.0 and s["index"].item() == 1
    )
    with pytest.raises(ValueError):
        ca.FeatureDataset(np.ones((3, 8)), np.array([0, 1]))


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_head_trains_with_the_shared_loop(tmp_path: Path, alpha: float) -> None:
    """The shared fit learns linearly separable unit-norm features."""
    seed_everything(0)
    rng = np.random.default_rng(0)
    y = np.arange(200) % 2
    x = rng.normal(size=(200, 16)) + y[:, None] * 1.5
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    train = DataLoader(ca.FeatureDataset(x[:150], y[:150]), batch_size=32, shuffle=True)
    val = DataLoader(ca.FeatureDataset(x[150:], y[150:]), batch_size=64)
    cfg = {
        "optimizer": {"lr": 1e-2, "weight_decay": 0.0},
        "schedule": {"epochs": 5, "warmup_epochs": 1},
        "loss": {"aux_weight": 0.0},
    }
    history = fit(
        ca.ClipAdapterHead(16, 4, alpha),
        train,
        val,
        y[150:],
        cfg,
        torch.device("cpu"),
        tmp_path / "head.pt",
    )
    assert history["val_auc"].max() > 0.95
