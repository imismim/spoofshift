"""Tests for spoofshift.depth_validation on synthetic depth maps."""

from __future__ import annotations

import numpy as np
import pytest

from spoofshift import depth_validation as dv

INVALID = (0, 2047)


def _scene(shift: tuple[int, int]) -> np.ndarray:
    """A 120x160 depth map: far background, a near 30x30 'face' moved by ``shift``."""
    d = np.random.default_rng(0).uniform(1300.0, 2000.0, (120, 160))
    x, y = 60 + shift[0], 40 + shift[1]
    d[y : y + 30, x : x + 30] = 800.0
    d[:5, :] = 0
    return d


def test_estimate_shift_finds_the_offset() -> None:
    """The near region is found where the face really is in the depth map."""
    box = (60, 40, 90, 70)
    assert dv.estimate_shift(_scene((14, -20)), box, INVALID, 30, 2, 0.15) == (14, -20)
    assert dv.estimate_shift(_scene((0, 0)), box, INVALID, 30, 2, 0.15) == (0, 0)


def test_estimate_shift_ties_prefer_small_shifts() -> None:
    """On a flat map every shift ties and the zero shift is returned."""
    flat = np.full((60, 60), 1000.0)
    assert dv.estimate_shift(flat, (20, 20, 30, 30), INVALID, 10, 2, 0.15) == (0, 0)


def test_estimate_shift_without_valid_depth() -> None:
    """A map without valid pixels gives no shift."""
    assert dv.estimate_shift(
        np.zeros((20, 20)), (5, 5, 10, 10), INVALID, 4, 2, 0.15
    ) == (0, 0)


def test_crop_depth_follows_the_shift_and_pads_invalid() -> None:
    """With the right shift the face sits in the crop centre; outside parts are 0."""
    d = _scene((14, -20))
    crop = dv.crop_depth(d, (60, 40, 90, 70), (14, -20), margin=1.0, size=30)
    assert crop.shape == (30, 30)
    assert np.all(crop == 800.0)
    edge = dv.crop_depth(d, (0, 0, 20, 20), (0, 0), margin=2.0, size=40)
    assert np.all(edge[:10, :10] == 0)
    assert np.all((edge == 0) | (edge == 800.0) | ((edge >= 1300) & (edge <= 2000)))


def test_face_region() -> None:
    """The face box covers the central 1 / margin of the crop."""
    rows, cols = dv.face_region(130, 1.3)
    assert (rows.start, rows.stop) == (15, 115)
    assert rows == cols


def test_depth_agreement_signs_and_invalid() -> None:
    """Pseudo-depth that grows with nearness correlates positively; invalid pixels are skipped."""
    kinect = np.tile(np.linspace(800, 1600, 10), (10, 1))
    pseudo = 1.0 - (kinect - 800) / 800
    kinect[0, :] = 0
    pseudo[0, :] = 99.0
    out = dv.depth_agreement(pseudo, kinect, INVALID)
    assert out["pearson"] == pytest.approx(1.0)
    assert out["spearman"] == pytest.approx(1.0)
    assert out["n_valid"] == 90
    assert np.isnan(dv.depth_agreement(pseudo, np.zeros((10, 10)), INVALID)["pearson"])
    flat = dv.depth_agreement(np.ones((10, 10)), kinect, INVALID)
    assert np.isnan(flat["spearman"])
