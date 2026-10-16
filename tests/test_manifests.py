"""Tests for spoofshift.manifests."""

from __future__ import annotations

import pandas as pd

from spoofshift.manifests import (
    build_test,
    build_trainval,
    build_video_test,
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


def _people(n_subjects: int = 20) -> pd.DataFrame:
    """Manifest with live, print, replay and mask_3d images for every subject."""
    rows = []
    for s in range(n_subjects):
        for group, n in [("live", 4), ("print", 3), ("replay", 2), ("mask_3d", 1)]:
            for i in range(n):
                rows.append(
                    {
                        "src_path": f"{s}/{group}_{i}.jpg",
                        "subject": f"s{s}",
                        "group": group,
                    }
                )
    return pd.DataFrame(rows)


def test_build_trainval_roles_groups_and_caps() -> None:
    """Groups are filtered, roles are subject-disjoint and caps are applied."""
    out = build_trainval(_people(), ["live", "print"], 0.25, {"live": 2}, seed=0)
    assert set(out["group"]) == {"live", "print"}
    assert subject_overlap(out) == {("train", "val"): 0}
    assert out[out["role"] == "val"]["subject"].nunique() == 5
    per = out.groupby(["subject", "group"]).size()
    assert per.xs("live", level="group").max() == 2
    assert per.xs("print", level="group").min() == 3
    assert list(out["src_path"]) == sorted(out["src_path"])


def test_build_trainval_is_deterministic() -> None:
    """The same seed gives the same manifest."""
    args = (["live", "print", "replay"], 0.2, {"live": 1, "print": 2}, 7)
    pd.testing.assert_frame_equal(
        build_trainval(_people(), *args), build_trainval(_people(), *args)
    )


def test_build_test_drops_trainval_subjects_and_caps() -> None:
    """Training subjects are removed, groups filtered, caps applied, role set to test."""
    out, dropped = build_test(
        _people(4),
        ["live", "mask_3d"],
        {"live": 2},
        seed=0,
        exclude_subjects={"s1", "x"},
    )
    assert dropped == ["s1"]
    assert "s1" not in set(out["subject"])
    assert set(out["group"]) == {"live", "mask_3d"}
    assert set(out["role"]) == {"test"}
    assert out.groupby(["subject", "group"]).size().max() == 2
    assert len(out) == 3 * (2 + 1)


def test_build_test_reports_only_kept_groups() -> None:
    """A training subject with only excluded groups in test is not reported."""
    df = _people(2)
    df = df[~((df["subject"] == "s0") & (df["group"] != "replay"))]
    _, dropped = build_test(df, ["live"], {}, seed=0, exclude_subjects={"s0"})
    assert dropped == []


def test_build_video_test_filters_groups_and_expands_frames() -> None:
    """Excluded groups are dropped before sampling; every kept video gets k frames."""
    df = pd.DataFrame(
        {
            "src_path": ["a.mov", "b.mov", "c.mov"],
            "group": ["live", "paper_mask", "mask_3d"],
        }
    )
    out = build_video_test(df, ["live", "mask_3d"], pd.Series([60, 60, 60]), k=10)
    assert len(out) == 20
    assert set(out["video"]) == {"a.mov", "c.mov"}
    assert set(out["role"]) == {"test"}
    assert list(out.loc[out["video"] == "c.mov", "frame"])[:2] == [3, 9]
