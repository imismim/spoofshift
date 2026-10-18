"""Tests for spoofshift.data.video on a small synthetic video."""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pytest

from spoofshift.data import video as vd

N_FRAMES = 12


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """A lossless 12-frame video whose frame i is filled with grey level 20 * i."""
    path = tmp_path / "toy.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30, (16, 8))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(np.full((8, 16, 3), 20 * i, dtype=np.uint8))
    writer.release()
    return path


def test_sample_frame_indices_hqwmca() -> None:
    """60 frames and k = 10 give the middle of every 6-frame segment."""
    assert vd.sample_frame_indices(60, 10) == [3, 9, 15, 21, 27, 33, 39, 45, 51, 57]


def test_sample_frame_indices_short_and_odd() -> None:
    """Short videos keep every frame; indices are distinct and inside the video."""
    assert vd.sample_frame_indices(4, 10) == [0, 1, 2, 3]
    assert vd.sample_frame_indices(0, 10) == []
    idx = vd.sample_frame_indices(97, 10)
    assert len(set(idx)) == 10
    assert idx == sorted(idx)
    assert 0 <= idx[0] and idx[-1] < 97


def test_sample_frame_indices_rejects_k() -> None:
    """k must be positive."""
    with pytest.raises(ValueError):
        vd.sample_frame_indices(10, 0)


def test_count_frames(video: Path, tmp_path: Path) -> None:
    """The container reports the frame count; a missing file gives 0."""
    assert vd.count_frames(video) == N_FRAMES
    assert vd.count_frames(tmp_path / "missing.avi") == 0


def test_read_frames_exact(video: Path) -> None:
    """Requested frames are decoded exactly; indices past the end are missing."""
    out = vd.read_frames(video, [1, 5, 11, 40])
    assert sorted(out) == [1, 5, 11]
    assert (out[5] == 100).all()
    assert out[11].shape == (8, 16, 3)
    assert vd.read_frames(video, []) == {}


def test_expand_frames() -> None:
    """Each video becomes k frame rows, videos without frames disappear."""
    df = pd.DataFrame({"src_path": ["a.mov", "b.mov", "c.mov"], "label": [0, 1, 1]})
    out = vd.expand_frames(df, pd.Series([60, 3, 0]), k=10)
    assert list(out["video"].value_counts().sort_index()) == [10, 3]
    assert list(out.loc[out["video"] == "b.mov", "frame"]) == [0, 1, 2]
    assert out["frame"].dtype.kind == "i"
    assert (out["src_path"] == out["video"]).all()
    assert list(out.loc[out["video"] == "a.mov", "label"].unique()) == [0]


@pytest.fixture
def hdf5_stream(tmp_path: Path) -> Path:
    """A 5-frame HDF5 colour stream in the 3DMAD layout (frames, RGB, height, width)."""

    color = np.zeros((5, 3, 4, 6), dtype=np.uint8)
    for i in range(5):
        color[i, 0] = 10 * i
        color[i, 2] = 200
    path = tmp_path / "01_01_01.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("Color_Data", data=color)
        f.create_dataset("Depth_Data", data=np.zeros((5, 1, 4, 6), dtype=np.uint16))
    return path


def test_hdf5_count_and_read(hdf5_stream: Path) -> None:
    """HDF5 frames are counted and returned as BGR height x width x 3 arrays."""
    assert vd.is_hdf5(hdf5_stream)
    assert vd.count_frames(hdf5_stream) == 5
    out = vd.read_frames(hdf5_stream, [4, 1, 9])
    assert sorted(out) == [1, 4]
    assert out[4].shape == (4, 6, 3)
    assert out[4].flags["C_CONTIGUOUS"]
    assert (out[4][:, :, 2] == 40).all()
    assert (out[4][:, :, 0] == 200).all()


def test_hdf5_without_colour_stream(tmp_path: Path) -> None:
    """A file without a known colour dataset counts as zero frames."""

    path = tmp_path / "x.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("Other", data=np.zeros(3))
    assert vd.count_frames(path) == 0


def test_hdf5_per_frame_group(tmp_path: Path) -> None:
    """Per-frame datasets in a group are ordered by name and returned as BGR."""
    path = tmp_path / "A_gen_i0_061.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("data/sr300/color")
        for i, name in enumerate(["16_37_01_300", "16_37_01_151", "16_37_02_000"]):
            frame = np.zeros((4, 2, 3), dtype=np.uint8)
            frame[:, :, 0] = 50 + i
            frame[:, :, 2] = 7
            g.create_dataset(name, data=frame)
        f.create_group("data/sr300/depth").create_dataset(
            "16_37_01_151", data=np.zeros((2, 2))
        )
    assert vd.count_frames(path) == 3
    out = vd.read_frames(path, [0, 2, 5])
    assert sorted(out) == [0, 2]
    assert out[0].shape == (4, 2, 3)
    assert (out[0][:, :, 2] == 51).all()
    assert (out[2][:, :, 2] == 52).all()
    assert (out[0][:, :, 0] == 7).all()
