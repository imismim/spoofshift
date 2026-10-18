"""Frame sampling for video datasets (HQ-WMCA, Replay-Attack, OULU-NPU, ...).

Consecutive frames of a short presentation video are strongly correlated, so only a few
frames per video are used, sampled uniformly in time. A frame manifest keeps ``src_path``
pointing to the video and adds the frame index in ``frame``; the crop pipeline reads the
frame from the video directly, so no intermediate image files are written.

Besides ordinary video files, frames can come from HDF5 files with a colour stream at the
first path of ``HDF5_COLOR_KEYS`` that exists. Two layouts are supported, both in RGB order
and returned as BGR like OpenCV video frames:

* one dataset of shape ``(frames, 3, height, width)`` (3DMAD, ``Color_Data``);
* a group with one ``(height, width, 3)`` dataset per frame, named by its timestamp, so the
  sorted names give the frame order (CSMAD, ``data/sr300/color``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

HDF5_SUFFIXES = (".hdf5", ".h5")
HDF5_COLOR_KEYS = ("Color_Data", "data/sr300/color")


def is_hdf5(path: str | Path) -> bool:
    """Whether a source file is an HDF5 colour stream rather than a video file."""
    return Path(path).suffix.lower() in HDF5_SUFFIXES


def _hdf5_color(f: h5py.File) -> h5py.Dataset | h5py.Group:
    """The colour stream of an open HDF5 file: one dataset, or a group of frame datasets.

    Raises:
        KeyError: If none of :data:`HDF5_COLOR_KEYS` is present.
    """
    for key in HDF5_COLOR_KEYS:
        if key in f:
            return f[key]
    raise KeyError(f"no colour stream {HDF5_COLOR_KEYS} in {f.filename}")


def sample_frame_indices(n_frames: int, k: int) -> list[int]:
    """Indices of ``k`` frames spread uniformly over a video.

    Each index is the start of the middle frame of one of ``k`` equal segments, e.g.
    ``3, 9, ..., 57`` for 60 frames and ``k = 10``.

    Args:
        n_frames: Number of frames in the video.
        k: Number of frames to keep.

    Returns:
        Sorted distinct indices; all frames when the video has at most ``k`` frames.

    Raises:
        ValueError: If ``k`` is not positive.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if n_frames <= k:
        return list(range(n_frames))
    return [int((i + 0.5) * n_frames / k) for i in range(k)]


def count_frames(path: str | Path) -> int:
    """Number of frames reported by the video container (0 when it cannot be opened)."""
    if is_hdf5(path):
        try:
            with h5py.File(path, "r") as f:
                color = _hdf5_color(f)
                if isinstance(color, h5py.Group):
                    return len(_frame_names(color))
                return int(color.shape[0])
        except (OSError, KeyError):
            return 0
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


def read_frames(path: str | Path, indices: Iterable[int]) -> dict[int, np.ndarray]:
    """Read selected frames of a video as BGR arrays.

    Video frames are decoded sequentially up to the largest index, which is exact for every
    codec, unlike seeking; HDF5 frames are read directly by index.

    Args:
        path: Video file or HDF5 colour stream.
        indices: Frame indices to keep.

    Returns:
        Frames by index; indices beyond the end of the video are missing.
    """
    wanted = set(indices)
    out: dict[int, np.ndarray] = {}
    if not wanted:
        return out
    if is_hdf5(path):
        return _read_hdf5_frames(path, wanted)
    last = max(wanted)
    cap = cv2.VideoCapture(str(path))
    try:
        i = 0
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if i in wanted:
                out[i] = frame
            i += 1
    finally:
        cap.release()
    return out


def _frame_names(group: h5py.Group) -> list[str]:
    """Names of the frame datasets of a per-frame colour group, in time order."""
    return sorted(k for k, v in group.items() if isinstance(v, h5py.Dataset))


def _read_hdf5_frames(path: str | Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Read frames of an HDF5 colour stream as contiguous BGR ``(height, width, 3)`` arrays."""
    with h5py.File(path, "r") as f:
        color = _hdf5_color(f)
        if isinstance(color, h5py.Group):
            names = _frame_names(color)
            return {
                i: np.ascontiguousarray(color[names[i]][()][:, :, ::-1])
                for i in sorted(wanted)
                if 0 <= i < len(names)
            }
        idx = sorted(i for i in wanted if 0 <= i < color.shape[0])
        if not idx:
            return {}
        frames = color[idx]
    return {
        i: np.ascontiguousarray(fr.transpose(1, 2, 0)[:, :, ::-1])
        for i, fr in zip(idx, frames)
    }


def expand_frames(df: pd.DataFrame, n_frames: pd.Series, k: int) -> pd.DataFrame:
    """Turn a video manifest into a frame manifest.

    Args:
        df: One row per video with a ``src_path`` column.
        n_frames: Number of frames of each video, aligned with ``df``.
        k: Frames to keep per video.

    Returns:
        One row per sampled frame with the video's columns, ``frame`` (index in the video)
        and ``video`` (the video's ``src_path``), in the order of ``df`` and then of
        ``frame``. Videos without frames get no rows.
    """
    frames = [sample_frame_indices(int(n), k) for n in n_frames.to_numpy()]
    out = df.assign(frame=frames).explode("frame", ignore_index=True)
    out = out.dropna(subset=["frame"])
    out["frame"] = out["frame"].astype(int)
    out["video"] = out["src_path"]
    return out.reset_index(drop=True)
