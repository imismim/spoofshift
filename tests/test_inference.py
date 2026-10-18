"""Tests for spoofshift.train.inference with an untrained model on synthetic crops (CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from spoofshift.models.mobilenet import build_model
from spoofshift.train import inference as inf

COMMON = {
    "backbone": {"arch": "mobilenet_v2", "weights": None, "dropout": 0.2},
    "input": {"size": 64, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
}
MODEL_CFG = {"name": "M2_test", "aux_target": None}


def _checkpoint(tmp_path: Path, complete: bool = True) -> tuple[Path, torch.nn.Module]:
    """Save a checkpoint of a fresh model, with or without the validation fields."""
    torch.manual_seed(0)
    model = build_model(COMMON, MODEL_CFG).eval()
    ckpt = {"state_dict": model.state_dict(), "epoch": 3, "val_auc": 0.9}
    if complete:
        ckpt.update(threshold=0.25, common=COMMON, model_cfg=MODEL_CFG)
    path = tmp_path / "m.pt"
    torch.save(ckpt, path)
    return path, model


def test_load_cnn_restores_weights_and_meta(tmp_path: Path) -> None:
    """The rebuilt model gives the same logits; the metadata comes without weights."""
    path, original = _checkpoint(tmp_path)
    model, meta = inf.load_cnn(path, torch.device("cpu"))
    x = torch.randn(2, 3, 64, 64)
    assert torch.allclose(model(x)["logit"], original(x)["logit"])
    assert meta["threshold"] == 0.25 and meta["epoch"] == 3
    assert "state_dict" not in meta
    assert not model.training


def test_load_cnn_requires_validation_fields(tmp_path: Path) -> None:
    """A checkpoint saved before the threshold step is rejected."""
    path, _ = _checkpoint(tmp_path, complete=False)
    with pytest.raises(KeyError):
        inf.load_cnn(path, torch.device("cpu"))


def test_score_manifest_row_order(tmp_path: Path) -> None:
    """Scores follow the manifest rows and match scoring the images one by one."""
    path, _ = _checkpoint(tmp_path)
    model, meta = inf.load_cnn(path, torch.device("cpu"))
    rows = []
    for i in range(5):
        rel = f"c/{i}.png"
        (tmp_path / "c").mkdir(exist_ok=True)
        Image.fromarray(np.full((64, 64, 3), 40 * i, np.uint8)).save(tmp_path / rel)
        rows.append({"crop_path": rel, "label": i % 2})
    df = pd.DataFrame(rows)
    scores = inf.score_manifest(
        model, df, tmp_path, meta["common"]["input"], torch.device("cpu"), 2, 0
    )
    assert scores.shape == (5,)
    single = inf.score_manifest(
        model,
        df.iloc[[3]],
        tmp_path,
        meta["common"]["input"],
        torch.device("cpu"),
        1,
        0,
    )
    assert scores[3] == pytest.approx(single[0], abs=1e-5)
