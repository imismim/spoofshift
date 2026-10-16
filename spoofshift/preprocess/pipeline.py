"""Building blocks of the batched, resumable and sharded face-cropping run.

``scripts/crop_faces.py`` only orchestrates these functions: it reads a raw manifest, detects
faces in batches, saves crops with :func:`crop_record` and merges the per-shard partial
manifests with :func:`merge_partials`.

A manifest of still images has one row per ``src_path``. A frame manifest of a video dataset
(see :mod:`spoofshift.data.video`) has a ``frame`` column and several rows per video; its
rows are identified by :func:`row_keys`, loaded one video at a time with
:func:`group_units` and :func:`load_unit`, and sharded by whole videos.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
import pandas as pd

from spoofshift.data.video import read_frames
from spoofshift.preprocess.face_crop import (
    iou,
    read_celeba_reference_box,
    select_face,
    square_crop,
)

T = TypeVar("T")
R = TypeVar("R")

CROP_COLUMNS = [
    "crop_path",
    "status",
    "det_score",
    "n_faces",
    "det_x1",
    "det_y1",
    "det_x2",
    "det_y2",
    "kps",
    "pad_fraction",
    "ref_iou",
]


def crop_record(
    faces: list[dict] | None,
    image: np.ndarray | None,
    rel: str,
    src_root: Path,
    out_root: Path,
    cfg: dict,
    frame: int | None = None,
) -> dict[str, Any]:
    """Crop the selected face of one image, save it and describe the result.

    Args:
        faces: Detections for the image; None when the image could not be read.
        image: The BGR image, or None when reading failed.
        rel: Image path relative to ``src_root``; the crop keeps it with a new extension.
        src_root: Dataset root.
        out_root: Folder of this dataset's crops; its name becomes the first part of
            ``crop_path``, so that ``crop_path`` is relative to ``crops_root``.
        cfg: Crop parameters (``margin``, ``size``, ``format``, ``jpeg_quality``).
        frame: Frame index when ``rel`` is a video; the crop is then saved as
            ``<video without extension>_f<frame, 3 digits>`` and no reference box is read.

    Returns:
        Values for :data:`CROP_COLUMNS`. ``status`` is ``ok``, ``read_error``, ``no_face``
        or ``write_error``; the other fields are empty unless the status is ``ok``.
        ``ref_iou`` is the IoU with the CelebA-Spoof reference box when one exists.
    """
    res: dict[str, Any] = {c: "" for c in CROP_COLUMNS}
    if image is None:
        res["status"] = "read_error"
        return res
    res["n_faces"] = len(faces)
    face = select_face(faces)
    if face is None:
        res["status"] = "no_face"
        return res

    crop = square_crop(image, face["box"], cfg["margin"], cfg["size"])
    ext = ".png" if cfg["format"] == "png" else ".jpg"
    rel_path = Path(rel)
    if frame is None:
        rel_out = rel_path.with_suffix(ext)
    else:
        rel_out = rel_path.parent / f"{rel_path.stem}_f{int(frame):03d}{ext}"
    out_path = out_root / rel_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = (
        [] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])]
    )
    if not cv2.imwrite(str(out_path), crop.image, params):
        res["status"] = "write_error"
        return res

    ref = (
        read_celeba_reference_box(src_root / rel, image.shape)
        if frame is None
        else None
    )
    x1, y1, x2, y2 = face["box"]
    res.update(
        crop_path=str(Path(out_root.name) / rel_out),
        status="ok",
        det_score=round(face["score"], 4),
        det_x1=round(x1, 1),
        det_y1=round(y1, 1),
        det_x2=round(x2, 1),
        det_y2=round(y2, 1),
        kps=" ".join(f"{v:.1f}" for v in face["kps"].reshape(-1)),
        pad_fraction=round(crop.pad_fraction, 4),
        ref_iou=round(iou(face["box"], ref), 4) if ref else "",
    )
    return res


def prefetch(
    items: Iterable[T], load: Callable[[T], R], threads: int, ahead: int
) -> Iterator[tuple[T, R]]:
    """Load items in background threads while keeping the input order.

    Args:
        items: Items to load, e.g. manifest rows.
        load: Function that loads one item, e.g. reads an image.
        threads: Number of loader threads.
        ahead: Maximum number of items loaded in advance.

    Yields:
        ``(item, load(item))`` in the order of ``items``.
    """
    with ThreadPoolExecutor(threads) as pool:
        it = iter(items)
        queue = deque((r, pool.submit(load, r)) for r in islice(it, ahead))
        while queue:
            item, fut = queue.popleft()
            nxt = next(it, None)
            if nxt is not None:
                queue.append((nxt, pool.submit(load, nxt)))
            yield item, fut.result()


def batched(stream: Iterable[T], size: int) -> Iterator[list[T]]:
    """Group a stream into lists of ``size`` items; the last list may be shorter."""
    batch: list[T] = []
    for item in stream:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def row_keys(df: pd.DataFrame) -> pd.Series:
    """Unique key of every manifest row: ``src_path``, plus ``#f<frame>`` for video frames."""
    if "frame" not in df.columns:
        return df["src_path"]
    return df["src_path"] + "#f" + df["frame"].astype(int).astype(str)


def group_units(rows: list[dict]) -> list[list[dict]]:
    """Group rows into loading units: one per image, or all consecutive rows of one video.

    Args:
        rows: Manifest rows as dicts, in manifest order.

    Returns:
        Lists of rows; together they contain every row once, in the input order.
    """
    if not rows or "frame" not in rows[0]:
        return [[r] for r in rows]
    units: list[list[dict]] = []
    for r in rows:
        if units and units[-1][0]["src_path"] == r["src_path"]:
            units[-1].append(r)
        else:
            units.append([r])
    return units


def load_unit(unit: list[dict], src_root: Path) -> list[np.ndarray | None]:
    """Read the BGR images of one unit from :func:`group_units`.

    Args:
        unit: One image row, or the frame rows of one video.
        src_root: Dataset root that ``src_path`` is relative to.

    Returns:
        One image per row, None where reading failed.
    """
    path = src_root / unit[0]["src_path"]
    if "frame" not in unit[0]:
        return [cv2.imread(str(path), cv2.IMREAD_COLOR)]
    frames = read_frames(path, [int(r["frame"]) for r in unit])
    return [frames.get(int(r["frame"])) for r in unit]


def shard_rows(df: pd.DataFrame, num_shards: int, shard: int) -> pd.DataFrame:
    """Rows handled by one shard.

    Images are dealt round-robin: every ``num_shards``-th row starting at ``shard``. Frame
    manifests are dealt by whole videos in the same way, so a video is decoded only once.

    Raises:
        ValueError: If ``shard`` is not in ``[0, num_shards)``.
    """
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard must be in [0, {num_shards}), got {shard}")
    if "frame" in df.columns:
        unit = pd.factorize(df["src_path"])[0]
    else:
        unit = np.arange(len(df))
    return df[unit % num_shards == shard]


def merge_partials(parts: list[pd.DataFrame], df: pd.DataFrame) -> pd.DataFrame | None:
    """Merge partial crop manifests into the final one.

    Rows not in ``df`` are dropped; for repeated row keys (see :func:`row_keys`) the last
    one wins (a later run overrides an earlier one).

    Args:
        parts: Partial manifests in the order they were written.
        df: The input manifest that defines the rows and their order.

    Returns:
        The merged manifest in the order of ``df``, or None while some rows of ``df``
        are still missing (other shards have not finished).
    """
    result = pd.concat(parts, ignore_index=True)
    if "frame" not in df.columns:
        result = result[result["src_path"].isin(df["src_path"])].drop_duplicates(
            "src_path", keep="last"
        )
        if len(result) < len(df):
            return None
        return result.set_index("src_path").loc[df["src_path"]].reset_index()
    key = row_keys(result)
    result = result[key.isin(set(row_keys(df)))].assign(_key=key)
    result = result.drop_duplicates("_key", keep="last")
    if len(result) < len(df):
        return None
    ordered = result.set_index("_key").loc[row_keys(df)]
    return ordered.reset_index(drop=True)


def iter_images(
    rows: list[dict], src_root: Path, threads: int, ahead: int
) -> Iterator[tuple[dict, np.ndarray | None]]:
    """Yield ``(row, image)`` in manifest order, reading images or videos ahead in threads.

    Args:
        rows: Manifest rows as dicts.
        src_root: Dataset root that ``src_path`` is relative to.
        threads: Number of loader threads.
        ahead: Approximate number of images held in memory in advance; for videos it is
            divided by the frames per video, so that whole videos are decoded at once.

    Yields:
        Every row with its BGR image, or None where reading failed.
    """
    units = group_units(rows)
    per_unit = max((len(u) for u in units), default=1)
    stream = prefetch(
        units, lambda u: load_unit(u, src_root), threads, max(1, ahead // per_unit)
    )
    for unit, images in stream:
        yield from zip(unit, images)
