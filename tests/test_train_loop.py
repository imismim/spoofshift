"""Tests for spoofshift.train.loop with a tiny model on synthetic data (CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from spoofshift.train import loop as tl

CFG = {
    "optimizer": {"lr": 0.05, "weight_decay": 0.0},
    "schedule": {"epochs": 4, "warmup_epochs": 1},
    "loss": {"aux_weight": 1.0},
}


class Toy(Dataset):
    """Bright images are attacks, dark images bona fide; the map equals the label."""

    def __init__(self, n: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.labels = (torch.arange(n) % 2).float()
        noise = torch.randn(n, 3, 8, 8, generator=g) * 0.3
        self.images = noise + self.labels[:, None, None, None] * 1.5 - 0.75

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Image, label and an 8x8 target map filled with the label."""
        return {
            "image": self.images[i],
            "label": self.labels[i],
            "map": torch.full((1, 8, 8), self.labels[i].item()),
        }


class TinyNet(nn.Module):
    """A one-layer convolutional net with an optional 4x4 map head."""

    def __init__(self, with_map: bool) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.head = nn.Linear(4, 1)
        self.map_head = nn.Conv2d(4, 1, 1) if with_map else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logit from pooled features; map from 4x4 pooled features."""
        f = torch.relu(self.conv(x))
        out = {"logit": self.head(f.mean(dim=(2, 3))).squeeze(1)}
        if self.map_head is not None:
            out["map"] = torch.sigmoid(self.map_head(nn.functional.avg_pool2d(f, 2)))
        return out


def test_lr_factor_warmup_and_cosine() -> None:
    """Linear warm-up to 1, then cosine decay towards 0."""
    assert tl.lr_factor(0, 4, 20) == pytest.approx(0.25)
    assert tl.lr_factor(3, 4, 20) == pytest.approx(1.0)
    assert tl.lr_factor(12, 4, 20) == pytest.approx(0.5)
    assert tl.lr_factor(19, 4, 20) < 0.02
    assert tl.lr_factor(30, 4, 20) == pytest.approx(0.0)


def test_compute_loss_with_and_without_map() -> None:
    """The map term uses the target resized to the head; it is absent without a map."""
    batch = {
        "label": torch.tensor([1.0, 0.0]),
        "map": torch.cat([torch.ones(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)]),
    }
    logit = torch.tensor([10.0, -10.0])
    base = tl.compute_loss({"logit": logit}, batch, aux_weight=1.0)
    assert base.item() < 1e-3
    wrong_map = torch.full((2, 1, 4, 4), 0.5)
    with_map = tl.compute_loss({"logit": logit, "map": wrong_map}, batch, 2.0)
    assert with_map.item() == pytest.approx(base.item() + 2.0 * 0.25, rel=1e-4)
    with pytest.raises(ValueError):
        tl.compute_loss(
            {"logit": logit, "map": wrong_map}, {"label": batch["label"]}, 1.0
        )


def _run(tmp_path: Path, with_map: bool, seed: int = 0):
    """Train the tiny net and return its history and validation labels."""
    tl.seed_everything(seed)
    train, val = Toy(64, 1), Toy(32, 2)
    train_loader = DataLoader(
        train,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val, batch_size=16, shuffle=False)
    model = TinyNet(with_map)
    history = tl.fit(
        model,
        train_loader,
        val_loader,
        val.labels.numpy(),
        CFG,
        torch.device("cpu"),
        tmp_path / "best.pt",
    )
    return model, history, val_loader


@pytest.mark.parametrize("with_map", [False, True])
def test_fit_learns_and_keeps_best_checkpoint(tmp_path: Path, with_map: bool) -> None:
    """The toy task is learned and the saved checkpoint is the best epoch."""
    _, history, _ = _run(tmp_path, with_map)
    assert list(history.columns) == [
        "epoch",
        "train_loss",
        "val_auc",
        "lr",
        "seconds",
        "best",
    ]
    assert len(history) == 4
    assert history["val_auc"].max() > 0.95
    ckpt = torch.load(tmp_path / "best.pt", weights_only=False)
    assert ckpt["val_auc"] == pytest.approx(history["val_auc"].max())
    assert ckpt["epoch"] == int(history.loc[history["val_auc"].idxmax(), "epoch"])
    assert history.loc[0, "best"]


def test_fit_is_reproducible(tmp_path: Path) -> None:
    """The same seed on CPU gives the same losses and AUCs."""
    _, h1, _ = _run(tmp_path / "a", with_map=True, seed=3)
    _, h2, _ = _run(tmp_path / "b", with_map=True, seed=3)
    np.testing.assert_allclose(h1["train_loss"], h2["train_loss"])
    np.testing.assert_allclose(h1["val_auc"], h2["val_auc"])


def test_predict_order_and_empty(tmp_path: Path) -> None:
    """Scores follow the loader order; an empty loader gives an empty array."""
    model, _, val_loader = _run(tmp_path, with_map=False)
    scores = tl.predict(model, val_loader, torch.device("cpu"))
    assert scores.shape == (32,)
    assert scores[1::2].mean() > scores[0::2].mean()
    empty = DataLoader(Toy(0, 0), batch_size=4)
    assert tl.predict(model, empty, torch.device("cpu")).shape == (0,)


def test_torch_device() -> None:
    """An explicit device is returned unchanged; auto picks an available one."""
    assert tl.torch_device("cpu") == torch.device("cpu")
    assert tl.torch_device("auto").type in {"cuda", "mps", "cpu"}
