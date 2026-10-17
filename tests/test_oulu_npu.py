"""Tests for spoofshift.data.oulu_npu on empty files with OULU-NPU names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import oulu_npu as ou

FILES = [
    "Test_files/1_3_36_1.avi",
    "Test_files/2_1_40_3.avi",
    "Test_files/6_2_55_5.avi",
    "Dev_files/4_1_21_4.avi",
    "Test_files/1_1_12_2.avi",
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake dataset with empty video and eye-location files."""
    for rel in FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
        (tmp_path / rel).with_suffix(".txt").touch()
    return tmp_path


def test_parse_name() -> None:
    """Phone, session, user and access type are decoded as integers."""
    assert ou.parse_name("1_3_36_2.avi") == {
        "phone": 1,
        "session": 3,
        "user": 36,
        "access": 2,
    }
    with pytest.raises(ValueError):
        ou.parse_name("1_3_36_2.txt")


def test_load_videos(root: Path) -> None:
    """Groups, labels and splits come from the name and folder; misplaced users count."""
    df, issues = ou.load_videos(root)
    assert len(df) == len(FILES)
    by = df.set_index("src_path")
    assert by.loc[FILES[0], "group"] == tx.LIVE
    assert by.loc[FILES[0], "label"] == 0
    assert by.loc[FILES[1], "spoof_type"] == "print_2"
    assert by.loc[FILES[1], "group"] == tx.PRINT
    assert by.loc[FILES[2], "group"] == tx.REPLAY
    assert by.loc[FILES[2], "subject"] == "oulu_55"
    assert by.loc[FILES[3], "official_split"] == "dev"
    assert by.loc[FILES[2], "phone"] == 6
    assert issues == {"n_videos": 5, "user_outside_split": 1, "unknown_access": 0}


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without videos is an error."""
    with pytest.raises(ValueError):
        ou.load_videos(tmp_path)


def test_oulu_taxonomy() -> None:
    """Every access type maps to live, print or replay."""
    groups = {tx.OULU_TYPE_TO_GROUP[n] for n in tx.OULU_ACCESS_TYPES.values()}
    assert groups == {tx.LIVE, tx.PRINT, tx.REPLAY}
