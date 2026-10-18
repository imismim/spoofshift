"""Tests for spoofshift.preprocess.face_crop on synthetic arrays (no faces, no model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spoofshift.preprocess import face_crop as fc


def _image(h: int = 100, w: int = 200) -> np.ndarray:
    """A uniform grey BGR image, so padding is easy to tell apart."""
    return np.full((h, w, 3), 128, dtype=np.uint8)


def test_square_crop_inside_image() -> None:
    """A box well inside the image gives a centred square without padding."""
    res = fc.square_crop(_image(), (80, 30, 120, 70), margin=1.5, size=32)
    assert res.image.shape == (32, 32, 3)
    assert res.square == (70, 20, 130, 80)
    assert res.pad_fraction == 0.0
    assert (res.image == 128).all()


def test_square_crop_uses_longer_side() -> None:
    """The square side follows the longer box side times the margin."""
    res = fc.square_crop(_image(), (90, 40, 110, 80), margin=1.0, size=16)
    x0, y0, x1, y1 = res.square
    assert x1 - x0 == y1 - y0 == 40


def test_square_crop_pads_outside_with_black() -> None:
    """Parts of the square outside the image are black and counted in pad_fraction."""
    res = fc.square_crop(_image(), (-10, -10, 10, 10), margin=1.0, size=20)
    assert res.square == (-10, -10, 10, 10)
    assert res.pad_fraction == pytest.approx(0.75)
    assert (res.image[:10, :10] == 0).all()
    assert (res.image[10:, 10:] == 128).all()


def test_square_crop_accepts_numpy_floats() -> None:
    """Boxes with numpy scalars give integer squares identical to Python floats."""
    box = (80.4, 30.6, 120.2, 70.9)
    a = fc.square_crop(_image(), box, 1.3, 32)
    b = fc.square_crop(_image(), tuple(np.float64(v) for v in box), 1.3, 32)
    assert a.square == b.square
    assert all(type(v) is int for v in b.square)
    assert np.array_equal(a.image, b.image)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),
        ((0, 0, 10, 10), (5, 0, 15, 10), 1 / 3),
        ((0, 0, 0, 0), (0, 0, 0, 0), 0.0),
    ],
)
def test_iou(a: fc.Box, b: fc.Box, expected: float) -> None:
    """IoU for identical, disjoint, half-overlapping and empty boxes."""
    assert fc.iou(a, b) == pytest.approx(expected)


def test_select_face_picks_largest_box() -> None:
    """The largest face wins regardless of its score."""
    small = {"box": (0, 0, 10, 10), "score": 0.99}
    large = {"box": (0, 0, 30, 30), "score": 0.91}
    assert fc.select_face([small, large]) is large


def test_select_face_empty() -> None:
    """No detections give None."""
    assert fc.select_face([]) is None


def test_read_celeba_reference_box_rescales(tmp_path: Path) -> None:
    """The 224x224 box is rescaled to the image size."""
    img = tmp_path / "000001.jpg"
    (tmp_path / "000001_BB.txt").write_text("56 112 112 56 0.99\n")
    box = fc.read_celeba_reference_box(img, (448, 224, 3))
    assert box == pytest.approx((56, 224, 168, 336))


@pytest.mark.parametrize("content", [None, "not numbers", "1 2 3"])
def test_read_celeba_reference_box_invalid(tmp_path: Path, content: str | None) -> None:
    """Missing, unreadable or short box files give None."""
    img = tmp_path / "000001.jpg"
    if content is not None:
        (tmp_path / "000001_BB.txt").write_text(content)
    assert fc.read_celeba_reference_box(img, (224, 224, 3)) is None


def test_square_box_matches_square_crop() -> None:
    """square_crop uses exactly the square of square_box."""
    box = (80.4, 30.6, 120.2, 70.9)
    assert fc.square_box(box, 1.3) == fc.square_crop(_image(), box, 1.3, 32).square
    x0, y0, x1, y1 = fc.square_box((0, 0, 10, 20), 1.5)
    assert x1 - x0 == y1 - y0 == 30
