"""Quality control of manifests with face crops.

The tables show whether face detection behaves differently across attack groups: a
group-dependent failure rate or crop quality would bias every protocol built from the
manifest. The contact sheet is for visual inspection only; it shows faces, so it is written
to the git-ignored reports folder and never committed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

LABEL_HEIGHT = 18


def report_dir(reports_root: Path, manifest: Path) -> Path:
    """Folder of the check report of a manifest: ``<reports_root>/<parent>/<stem>``.

    The parent folder (usually the dataset) keeps reports of equally named manifests of
    different datasets, such as ``celeba_spoof/test_crops.csv`` and
    ``hq_wmca/test_crops.csv``, apart.
    """
    return reports_root / manifest.parent.name / manifest.stem


def failure_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Share of images without a usable crop in each group.

    Args:
        df: Manifest with ``group`` and ``status`` columns (all rows, not only ``ok``).

    Returns:
        One row per group with ``n``, ``failed`` and ``failure_rate`` (4 decimals).
    """
    return (
        df.assign(failed=df["status"] != "ok")
        .groupby("group")
        .agg(n=("failed", "size"), failed=("failed", "sum"))
        .assign(failure_rate=lambda t: (t["failed"] / t["n"]).round(4))
        .reset_index()
    )


def detection_quality(
    ok: pd.DataFrame, score_quantile: float, ref_iou_min: float
) -> pd.DataFrame:
    """Detection quality of usable crops in each group.

    Args:
        ok: Rows with ``status == "ok"``.
        score_quantile: Lower quantile of the detection score to report.
        ref_iou_min: IoU with the reference box below which a crop counts as off.

    Returns:
        One row per group with the ``score_quantile`` of ``det_score``, the share of images
        with more than one face, the share of padded crops and, when reference boxes exist,
        the median IoU and the share of IoU below ``ref_iou_min``. Values have 3 decimals.
    """
    by_group = ok.groupby("group")
    stats = by_group.agg(
        **{
            f"det_score_p{round(score_quantile * 100):02d}": (
                "det_score",
                lambda s: round(s.quantile(score_quantile), 3),
            ),
            "multi_face_share": ("n_faces", lambda s: round((s > 1).mean(), 3)),
            "padded_share": ("pad_fraction", lambda s: round((s > 0).mean(), 3)),
        }
    )
    if "ref_iou" in ok and ok["ref_iou"].notna().any():
        stats["ref_iou_median"] = by_group["ref_iou"].median().round(3)
        stats[f"ref_iou_below_{ref_iou_min}"] = by_group["ref_iou"].apply(
            lambda s: round((s < ref_iou_min).mean(), 3)
        )
    return stats.reset_index()


def contact_sheet(
    df: pd.DataFrame, crops_root: Path, per_group: int, seed: int, tile: int
) -> Image.Image:
    """Grid of random crops, one labelled row per group.

    Args:
        df: Usable rows with ``group`` and ``crop_path`` columns.
        crops_root: Folder that ``crop_path`` is relative to.
        per_group: Number of crops per row.
        seed: Seed of the random sample.
        tile: Side of one crop on the sheet in pixels.

    Returns:
        The sheet as an RGB image.
    """
    groups = sorted(df["group"].unique())
    row_h = tile + LABEL_HEIGHT
    sheet = Image.new("RGB", (tile * per_group, row_h * len(groups)), "white")
    draw = ImageDraw.Draw(sheet)
    for gi, group in enumerate(groups):
        part = df[df["group"] == group]
        sample = part.sample(n=min(per_group, len(part)), random_state=seed)
        y = gi * row_h
        draw.text((4, y + 2), f"{group} (n={len(part)})", fill="black")
        for ci, rel in enumerate(sample["crop_path"]):
            img = Image.open(crops_root / rel).convert("RGB").resize((tile, tile))
            sheet.paste(img, (ci * tile, y + LABEL_HEIGHT))
    return sheet
