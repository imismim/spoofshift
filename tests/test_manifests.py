"""Tests for spoofshift.manifests."""

from __future__ import annotations

import pandas as pd

from spoofshift.manifests import (
    cap_per_subject,
    counts_table,
    split_subjects,
    subject_overlap,
)


def _df() -> pd.DataFrame:
    """Small manifest with three subjects and two groups."""
    return pd.DataFrame(
        {
            "src_path": [f"img_{i}.jpg" for i in range(7)],
            "subject": ["s1", "s1", "s1", "s2", "s2", "s3", "s3"],
            "group": ["live", "live", "print", "live", "print", "print", "print"],
        }
    )


def test_split_subjects_is_disjoint_and_complete() -> None:
    """Train and val share no subject and together cover all subjects."""
    subjects = [f"s{i}" for i in range(20)] * 2
    train, val = split_subjects(subjects, 0.25, seed=0)
    assert not (train & val)
    assert train | val == set(subjects)
    assert len(val) == 5


def test_split_subjects_is_deterministic() -> None:
    """The same seed gives the same split regardless of input order."""
    subjects = [f"s{i}" for i in range(20)]
    assert split_subjects(subjects, 0.3, 1) == split_subjects(subjects[::-1], 0.3, 1)


def test_cap_per_subject() -> None:
    """At most caps[group] images per (subject, group); uncapped groups are kept."""
    out = cap_per_subject(_df(), {"print": 1}, seed=0)
    per = out.groupby(["subject", "group"]).size()
    assert per[("s3", "print")] == 1
    assert per[("s1", "live")] == 2
    assert len(out) == 6


def test_counts_table() -> None:
    """Images and unique subjects are counted per group."""
    out = counts_table(_df(), ["group"]).set_index("group")
    assert out.loc["print", "n_images"] == 4
    assert out.loc["print", "n_subjects"] == 3
    assert out.loc["live", "n_subjects"] == 2


def test_subject_overlap() -> None:
    """Shared subjects are counted for every pair of roles."""
    df = _df().assign(role=["train", "train", "train", "val", "val", "val", "test"])
    assert subject_overlap(df) == {
        ("test", "train"): 0,
        ("test", "val"): 1,
        ("train", "val"): 0,
    }
