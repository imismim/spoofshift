"""Frame sampling for video datasets (HQ-WMCA, Replay-Attack, OULU-NPU, ...).

Consecutive frames of a short presentation video are strongly correlated, so only a few
frames per video are used, sampled uniformly in time. A frame manifest keeps ``src_path``
pointing to the video and adds the frame index in ``frame``; the crop pipeline reads the
frame from the video directly, so no intermediate image files are written.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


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
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


def read_frames(path: str | Path, indices: Iterable[int]) -> dict[int, np.ndarray]:
    """Read selected frames of a video as BGR arrays.

    Frames are decoded sequentially up to the largest index, which is exact for every
    codec, unlike seeking.

    Args:
        path: Video file.
        indices: Frame indices to keep.

    Returns:
        Frames by index; indices beyond the end of the video are missing.
    """
    wanted = set(indices)
    out: dict[int, np.ndarray] = {}
    if not wanted:
        return out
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
