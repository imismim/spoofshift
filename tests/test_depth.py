"""Tests for spoofshift.depth (storage and targets; the model itself is not loaded)."""

from __future__ import annotations

import pickle
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from spoofshift import depth as dp


def test_normalize_depth() -> None:
    """Maps are scaled to [0, 1]; a constant map becomes zeros."""
    out = dp.normalize_depth(np.array([[2.0, 4.0], [6.0, 10.0]]))
    np.testing.assert_allclose(out, [[0.0, 0.25], [0.5, 1.0]])
    assert np.all(dp.normalize_depth(np.full((3, 3), 7.0)) == 0.0)


def test_depth_file() -> None:
    """The cache path mirrors the crop path with a .npy suffix."""
    p = dp.depth_file(Path("/c/depth"), "celeba_spoof/Data/train/1/live/a.jpg")
    assert p == Path("/c/depth/celeba_spoof/Data/train/1/live/a.npy")


def test_save_depth_resizes_and_normalises(tmp_path: Path) -> None:
    """Saved maps are float16, store_size square and within [0, 1]."""
    path = tmp_path / "a" / "b.npy"
    dp.save_depth(path, np.random.default_rng(0).random((224, 224)) * 50, store_size=16)
    d = np.load(path)
    assert d.dtype == np.float16 and d.shape == (16, 16)
    assert d.min() >= 0 and d.max() <= 1


def test_pseudo_depth_target(tmp_path: Path) -> None:
    """Bona fide crops load their map at crop size; attacks get zeros; missing maps fail."""
    ramp = np.tile(np.linspace(0, 1, 16, dtype=np.float32), (16, 1))
    dp.save_depth(dp.depth_file(tmp_path, "x/live.jpg"), ramp, store_size=16)
    fn = pickle.loads(
        pickle.dumps(partial(dp.pseudo_depth_target, size=32, depth_root=tmp_path))
    )
    live = fn({"label": 0, "crop_path": "x/live.jpg"})
    assert live.shape == (32, 32) and live.dtype == np.float32
    assert live[:, -1].mean() > live[:, 0].mean()
    attack = fn({"label": 1, "crop_path": "x/missing.jpg"})
    assert attack.shape == (32, 32) and np.all(attack == 0)
    with pytest.raises(FileNotFoundError):
        fn({"label": 0, "crop_path": "x/missing.jpg"})
