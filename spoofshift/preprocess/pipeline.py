"""Building blocks of the batched, resumable and sharded face-cropping run.

``scripts/crop_faces.py`` only orchestrates these functions: it reads a raw manifest, detects
faces in batches, saves crops with :func:`crop_record` and merges the per-shard partial
manifests with :func:`merge_partials`.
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
    rel_out = Path(rel).with_suffix(ext)
    out_path = out_root / rel_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = (
        [] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])]
    )
    if not cv2.imwrite(str(out_path), crop.image, params):
        res["status"] = "write_error"
        return res

    ref = read_celeba_reference_box(src_root / rel, image.shape)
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


def shard_rows(df: pd.DataFrame, num_shards: int, shard: int) -> pd.DataFrame:
    """Rows handled by one shard: every ``num_shards``-th row starting at ``shard``.

    Raises:
        ValueError: If ``shard`` is not in ``[0, num_shards)``.
    """
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard must be in [0, {num_shards}), got {shard}")
    return df[np.arange(len(df)) % num_shards == shard]


def merge_partials(parts: list[pd.DataFrame], df: pd.DataFrame) -> pd.DataFrame | None:
    """Merge partial crop manifests into the final one.

    Rows not in ``df`` are dropped; for repeated ``src_path`` values the last one wins
    (a later run overrides an earlier one).

    Args:
        parts: Partial manifests in the order they were written.
        df: The input manifest that defines the rows and their order.

    Returns:
        The merged manifest in the order of ``df``, or None while some rows of ``df``
        are still missing (other shards have not finished).
    """
    result = pd.concat(parts, ignore_index=True)
    result = result[result["src_path"].isin(df["src_path"])].drop_duplicates(
        "src_path", keep="last"
    )
    if len(result) < len(df):
        return None
    return result.set_index("src_path").loc[df["src_path"]].reset_index()
