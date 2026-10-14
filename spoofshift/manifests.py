"""Helpers for building and checking manifests.

A manifest is a CSV with one row per image. Required columns:
  dataset, src_path, subject, label, spoof_type, group
Optional columns added later: role (train/val/test), protocol, crop_path, det_* ...
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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
