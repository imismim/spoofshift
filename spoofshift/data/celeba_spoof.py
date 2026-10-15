"""Reader for CelebA-Spoof labels (metas/intra_test/{train,test}_label.json).

Each label entry is a list of 44 integers:
  [0:40] face attributes, [40] spoof type, [41] illumination, [42] environment, [43] live/spoof flag.
Image paths have the form ``Data/<split>/<subject>/<live|spoof>/<file>``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import (
    CELEBA_ENVIRONMENT,
    CELEBA_ILLUMINATION,
    CELEBA_SPOOF_TYPES,
    CELEBA_TYPE_TO_GROUP,
    LIVE,
    MASK_3D,
)

DATASET_NAME = "celeba_spoof"
LABEL_DIR = Path("metas") / "intra_test"
IDX_SPOOF_TYPE, IDX_ILLUMINATION, IDX_ENVIRONMENT, IDX_LABEL = 40, 41, 42, 43


def load_labels(root: str | Path, split: str) -> tuple[pd.DataFrame, dict]:
    """Load the official intra-test labels of one split.

    Args:
        root: CelebA-Spoof root folder.
        split: ``"train"`` or ``"test"``.

    Returns:
        A DataFrame with one row per image (``src_path`` is relative to ``root``) and a
        dict with data-quality counters.
    """
    root = Path(root)
    with open(root / LABEL_DIR / f"{split}_label.json", "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for rel_path, vec in raw.items():
        parts = Path(rel_path).parts
        spoof_type_id = int(vec[IDX_SPOOF_TYPE])
        spoof_type = CELEBA_SPOOF_TYPES.get(spoof_type_id, f"unknown_{spoof_type_id}")
        rows.append(
            {
                "dataset": DATASET_NAME,
                "src_path": rel_path,
                "official_split": split,
                "subject": f"celeba_{parts[2]}",
                "folder": parts[3],
                "spoof_type_id": spoof_type_id,
                "spoof_type": spoof_type,
                "group": CELEBA_TYPE_TO_GROUP.get(spoof_type, "other"),
                "illumination": CELEBA_ILLUMINATION.get(
                    int(vec[IDX_ILLUMINATION]), str(vec[IDX_ILLUMINATION])
                ),
                "environment": CELEBA_ENVIRONMENT.get(
                    int(vec[IDX_ENVIRONMENT]), str(vec[IDX_ENVIRONMENT])
                ),
                "label": int(vec[IDX_LABEL]),
            }
        )
    df = pd.DataFrame(rows)

    issues = {
        "n_entries": len(df),
        "label_vs_folder_mismatch": int(
            ((df["label"] == 1) != (df["folder"] == "spoof")).sum()
        ),
        "live_label_with_spoof_type": int(
            ((df["label"] == 0) & (df["spoof_type_id"] != 0)).sum()
        ),
        "spoof_label_with_live_type": int(
            ((df["label"] == 1) & (df["spoof_type_id"] == 0)).sum()
        ),
        "unknown_spoof_type": int(df["spoof_type"].str.startswith("unknown_").sum()),
    }
    return df, issues


def missing_files(root: str | Path, df: pd.DataFrame) -> list[str]:
    """Return label entries whose image file does not exist on disk.

    Args:
        root: CelebA-Spoof root folder.
        df: Labels as returned by :func:`load_labels`.

    Returns:
        The ``src_path`` values that are not files under ``root``.
    """
    root = Path(root)
    return [p for p in df["src_path"] if not (root / p).is_file()]


def mask3d_per_subject(df: pd.DataFrame) -> pd.DataFrame:
    """Count 3D-mask images per subject, with the subject's number of live images.

    Args:
        df: Labels with ``official_split``, ``subject`` and ``group`` columns.

    Returns:
        One row per (official_split, subject) that has 3D-mask images, with columns
        ``n_mask3d_images`` and ``n_live_images`` (0 when the subject has no live images).
    """
    m3d = df[df["group"] == MASK_3D]
    per_subject = (
        m3d.groupby(["official_split", "subject"])
        .size()
        .rename("n_mask3d_images")
        .reset_index()
    )
    live_counts = (
        df[df["group"] == LIVE]
        .groupby("subject")
        .size()
        .rename("n_live_images")
        .reset_index()
    )
    per_subject = per_subject.merge(live_counts, on="subject", how="left").fillna(
        {"n_live_images": 0}
    )
    per_subject["n_live_images"] = per_subject["n_live_images"].astype(int)
    return per_subject


def conditions_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of capture conditions of attack images within each attack group.

    Shows whether 3D masks were captured under different illumination and environment
    than print and replay attacks.

    Args:
        df: Labels with ``group``, ``illumination`` and ``environment`` columns.

    Returns:
        One row per (group, illumination, environment) with ``n_images`` and
        ``share_within_group``.
    """
    attacks = df[df["group"] != LIVE]
    cond = (
        attacks.groupby(["group", "illumination", "environment"])
        .size()
        .rename("n_images")
        .reset_index()
    )
    cond["share_within_group"] = cond["n_images"] / cond.groupby("group")[
        "n_images"
    ].transform("sum")
    return cond


def drop_label_folder_mismatch(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop images whose live/spoof label contradicts their ``live`` / ``spoof`` folder.

    Such images are ambiguous, so they are kept out of every manifest.

    Args:
        df: Labels as returned by :func:`load_labels`.

    Returns:
        The consistent rows and the number of dropped rows.
    """
    mismatch = (df["label"] == 1) != (df["folder"] == "spoof")
    return df[~mismatch], int(mismatch.sum())
