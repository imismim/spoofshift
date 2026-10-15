"""Tests for spoofshift.preprocess.pipeline on synthetic images (no faces, no model)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from spoofshift.preprocess import pipeline as pl

CFG = {"margin": 1.0, "size": 16, "format": "png", "jpeg_quality": 95}


def _face(box: tuple[float, float, float, float], score: float = 0.99) -> dict:
    """A detection dict as produced by FaceDetector."""
    return {"box": box, "kps": np.arange(10, dtype=float), "score": score}


def test_crop_record_ok(tmp_path: Path) -> None:
    """A detected face is cropped, saved and described."""
    image = np.full((40, 60, 3), 200, dtype=np.uint8)
    out_root = tmp_path / "crops" / "toy"
    faces = [_face((10.04, 10, 30, 30)), _face((0, 0, 5, 5))]
    res = pl.crop_record(faces, image, "a/b/img.jpg", tmp_path / "src", out_root, CFG)
    assert set(res) == set(pl.CROP_COLUMNS)
    assert res["status"] == "ok"
    assert res["crop_path"] == str(Path("toy") / "a" / "b" / "img.png")
    assert res["n_faces"] == 2
    assert res["det_x1"] == 10.0
    assert res["pad_fraction"] == 0.0
    assert res["ref_iou"] == ""
    saved = cv2.imread(str(out_root / "a" / "b" / "img.png"))
    assert saved.shape == (16, 16, 3)


def test_crop_record_ref_iou(tmp_path: Path) -> None:
    """With a CelebA-Spoof box file next to the image, ref_iou is filled in."""
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "a" / "img_BB.txt").write_text("0 0 224 224 1.0\n")
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    res = pl.crop_record(
        [_face((0, 0, 10, 20))], image, "a/img.jpg", src, tmp_path / "toy", CFG
    )
    assert res["ref_iou"] == 0.5


def test_crop_record_read_error(tmp_path: Path) -> None:
    """An unreadable image gives read_error and no file."""
    res = pl.crop_record(None, None, "x.jpg", tmp_path, tmp_path / "toy", CFG)
    assert res["status"] == "read_error"
    assert not (tmp_path / "toy").exists()


def test_crop_record_no_face(tmp_path: Path) -> None:
    """No detection gives no_face with the number of faces set to 0."""
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    res = pl.crop_record([], image, "x.jpg", tmp_path, tmp_path / "toy", CFG)
    assert res["status"] == "no_face"
    assert res["n_faces"] == 0
    assert res["crop_path"] == ""


def test_prefetch_keeps_order() -> None:
    """Items come back in input order even when later ones load faster."""

    def slow_first(i: int) -> int:
        """Sleep longer for smaller numbers."""
        time.sleep(0.01 * (5 - i))
        return i * i

    out = list(pl.prefetch(range(5), slow_first, threads=4, ahead=3))
    assert out == [(i, i * i) for i in range(5)]


def test_batched() -> None:
    """Full batches and a shorter last batch."""
    assert list(pl.batched(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    assert list(pl.batched([], 3)) == []


def test_shard_rows_partition() -> None:
    """Shards are disjoint and together cover the manifest."""
    df = pd.DataFrame({"src_path": [f"{i}.jpg" for i in range(10)]})
    shards = [pl.shard_rows(df, 3, k) for k in range(3)]
    assert sum(len(s) for s in shards) == len(df)
    assert set().union(*(set(s["src_path"]) for s in shards)) == set(df["src_path"])
    assert list(shards[1]["src_path"]) == ["1.jpg", "4.jpg", "7.jpg"]


def test_shard_rows_invalid() -> None:
    """A shard index outside [0, num_shards) is rejected."""
    with pytest.raises(ValueError):
        pl.shard_rows(pd.DataFrame({"src_path": []}), 2, 2)


def test_merge_partials_order_and_last_wins() -> None:
    """The result follows the manifest order, extra rows are dropped, reruns override."""
    df = pd.DataFrame({"src_path": ["a", "b", "c"]})
    p0 = pd.DataFrame({"src_path": ["c", "a", "z"], "status": ["ok", "no_face", "ok"]})
    p1 = pd.DataFrame({"src_path": ["b", "a"], "status": ["ok", "ok"]})
    out = pl.merge_partials([p0, p1], df)
    assert list(out["src_path"]) == ["a", "b", "c"]
    assert list(out["status"]) == ["ok", "ok", "ok"]


def test_merge_partials_incomplete() -> None:
    """While rows are missing the merge returns None."""
    df = pd.DataFrame({"src_path": ["a", "b"]})
    assert pl.merge_partials([pd.DataFrame({"src_path": ["a"]})], df) is None
