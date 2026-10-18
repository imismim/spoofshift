"""Tests for spoofshift.train.targets."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from spoofshift.depth import depth_file, save_depth
from spoofshift.train.targets import map_fn_for


def test_no_target_for_m2(tmp_path: Path) -> None:
    """M2 has no auxiliary map."""
    assert map_fn_for(None, 8, tmp_path) is None


def test_binary_map(tmp_path: Path) -> None:
    """M3a maps are filled with the label and picklable."""
    fn = pickle.loads(pickle.dumps(map_fn_for("binary_map", 8, tmp_path)))
    assert fn({"label": 1}).shape == (8, 8) and np.all(fn({"label": 1}) == 1)


def test_pseudo_depth(tmp_path: Path) -> None:
    """M3b maps come from the depth cache for bona fide crops and are zero for attacks."""
    save_depth(depth_file(tmp_path, "a/b.jpg"), np.eye(4) * 3, store_size=4)
    fn = pickle.loads(pickle.dumps(map_fn_for("pseudo_depth", 8, tmp_path)))
    live = fn({"label": 0, "crop_path": "a/b.jpg"})
    assert live.shape == (8, 8) and live.max() > 0
    assert np.all(fn({"label": 1, "crop_path": "a/b.jpg"}) == 0)


def test_unknown_target(tmp_path: Path) -> None:
    """Unknown targets are rejected."""
    with pytest.raises(ValueError):
        map_fn_for("segmentation", 8, tmp_path)
