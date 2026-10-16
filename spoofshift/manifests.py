"""Helpers for building and checking manifests.

A manifest is a CSV with one row per image. Required columns:
  dataset, src_path, subject, label, spoof_type, group
Optional columns added later: role (train/val/test), protocol, crop_path, det_* ...
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spoofshift.data.video import expand_frames


def split_subjects(
    subjects: list[str], val_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    """Randomly split subject ids into (train, val); the split is subject-disjoint by construction."""
    subjects = sorted(set(subjects))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subjects))
    n_val = round(len(subjects) * val_fraction)
    val = {subjects[i] for i in order[:n_val]}
    return set(subjects) - val, val


def cap_per_subject(df: pd.DataFrame, caps: dict[str, int], seed: int) -> pd.DataFrame:
    """Keep at most caps[group] randomly chosen images per (subject, group)."""
    parts = []
    for (subject, group), part in df.groupby(["subject", "group"], sort=True):
        k = caps.get(group)
        if k is None or len(part) <= k:
            parts.append(part)
        else:
            parts.append(part.sample(n=k, random_state=seed))
    return pd.concat(parts).sort_values("src_path").reset_index(drop=True)


def counts_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Number of images and unique subjects for each combination of `by` columns."""
    return (
        df.groupby(by)
        .agg(n_images=("src_path", "size"), n_subjects=("subject", "nunique"))
        .reset_index()
    )


def subject_overlap(df: pd.DataFrame, col: str = "role") -> dict[tuple[str, str], int]:
    """Number of shared subjects for every pair of values in `col` (must be 0 for train/val/test)."""
    values = sorted(df[col].dropna().unique())
    sets = {v: set(df.loc[df[col] == v, "subject"]) for v in values}
    return {
        (a, b): len(sets[a] & sets[b])
        for i, a in enumerate(values)
        for b in values[i + 1 :]
    }


def build_trainval(
    df: pd.DataFrame,
    include_groups: list[str],
    val_fraction: float,
    max_per_subject: dict[str, int],
    seed: int,
) -> pd.DataFrame:
    """Build a subject-disjoint train/val manifest.

    Keeps only ``include_groups``, assigns each subject to ``train`` or ``val`` with
    :func:`split_subjects` and then caps the images per (subject, group) with
    :func:`cap_per_subject`.

    Args:
        df: Image rows with ``src_path``, ``subject`` and ``group`` columns.
        include_groups: Groups allowed in train/val.
        val_fraction: Share of subjects that go to validation.
        max_per_subject: Cap on images per (subject, group), by group.
        seed: Seed for the subject split and the capping.

    Returns:
        The manifest with a ``role`` column, sorted by ``src_path``.

    Raises:
        ValueError: If a subject ends up in both roles.
    """
    df = df[df["group"].isin(include_groups)].copy()
    _, val_subj = split_subjects(df["subject"].tolist(), val_fraction, seed)
    df["role"] = df["subject"].map(lambda s: "val" if s in val_subj else "train")
    df = cap_per_subject(df, max_per_subject, seed)
    overlap = subject_overlap(df, "role")
    if any(overlap.values()):
        raise ValueError(f"subject overlap between roles: {overlap}")
    return df


def build_test(
    df: pd.DataFrame,
    include_groups: list[str],
    max_per_subject: dict[str, int],
    seed: int,
    exclude_subjects: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Build a test manifest whose subjects never appear in training or validation.

    Args:
        df: Image rows with ``src_path``, ``subject`` and ``group`` columns.
        include_groups: Groups kept for the protocols (bona fide and attacks).
        max_per_subject: Cap on images per (subject, group), by group.
        seed: Seed of the capping.
        exclude_subjects: Subjects used in train/val; all their rows are dropped.

    Returns:
        The manifest with ``role = "test"``, sorted by ``src_path``, and the sorted list of
        subjects that were dropped because they are in ``exclude_subjects``.
    """
    df = df[df["group"].isin(include_groups)]
    dropped = sorted(set(df["subject"]) & set(exclude_subjects))
    df = df[~df["subject"].isin(dropped)].copy()
    df["role"] = "test"
    return cap_per_subject(df, max_per_subject, seed), dropped


def build_video_test(
    df: pd.DataFrame, include_groups: list[str], n_frames: pd.Series, k: int
) -> pd.DataFrame:
    """Build a frame-level test manifest from a video manifest, using every video.

    No per-subject cap is applied: video datasets have few attack identities, and the
    unequal weight of subjects is handled at the bootstrap stage.

    Args:
        df: One row per video with ``src_path`` and ``group`` columns.
        include_groups: Groups kept for the protocols.
        n_frames: Number of frames of each video, aligned with ``df``.
        k: Frames sampled uniformly per video.

    Returns:
        One row per sampled frame with ``frame``, ``video`` and ``role = "test"``.
    """
    keep = df["group"].isin(include_groups).to_numpy()
    frames = expand_frames(df[keep], n_frames[keep], k)
    return frames.assign(role="test")
