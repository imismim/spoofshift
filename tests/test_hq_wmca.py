"""Tests for spoofshift.data.hq_wmca on empty files with HQ-WMCA names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import hq_wmca as hq

FILES = [
    "Bonafide/1_01_0035_0000_00_00_000-241b2419.mov",
    "Bonafide/1_01_0005_0000_00_01_000-0b84c340.mov",
    "Impersonation/Flexiblemask/1_02_0109_0001_06_01_016-5b5f2377.mov",
    "Impersonation/Print/1_03_0018_0000_03_02_002-c5707cef.mov",
    "Impersonation/Rigidmask/1_01_0001_0000_05_03_001-36c09a98.mov",
    "Impersonation/Papermask/1_01_0001_0000_07_00_001-272ac300.mov",
    "Impersonation/Replay/1_01_0001_0000_05_02_001-0194f567.mov",
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake RGB distribution with empty video files."""
    for rel in FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    return tmp_path


def test_parse_name_readme_example() -> None:
    """The flexible-mask example of the README is decoded field by field."""
    f = hq.parse_name("1_02_0109_0001_06_01_016-5b5f2377.mov")
    assert f == {
        "site": "1",
        "session": "02",
        "client": "0109",
        "presenter": "0001",
        "type": "06",
        "subtype": "01",
        "pai": "016",
        "trial": "5b5f2377",
    }


@pytest.mark.parametrize(
    "name", ["1_02_0109_0001_06_01_016.mov", "1_02_0109_0001_06_01_016-5b5f2377.mp4"]
)
def test_parse_name_rejects_other_names(name: str) -> None:
    """Names without a trial id or with another extension are rejected."""
    with pytest.raises(ValueError):
        hq.parse_name(name)


def test_load_videos_rows(root: Path) -> None:
    """Subject, presenter, session, groups and labels come from the file name."""
    df, _ = hq.load_videos(root)
    assert len(df) == len(FILES)
    row = df.set_index("src_path").loc[FILES[2]]
    assert row["subject"] == "hqwmca_0109"
    assert row["presenter"] == "hqwmca_0001"
    assert row["session"] == 2
    assert row["spoof_type"] == "flexible_mask"
    assert row["group"] == tx.MASK_3D
    assert row["label"] == 1
    groups = df.set_index("src_path")["group"]
    assert groups[FILES[0]] == tx.LIVE
    assert groups[FILES[1]] == tx.LIVE
    assert groups[FILES[3]] == tx.PRINT
    assert groups[FILES[4]] == tx.MASK_3D
    assert groups[FILES[5]] == tx.PAPER_MASK
    assert set(df.loc[df["group"] == tx.LIVE, "label"]) == {0}


def test_load_videos_flags_folder_mismatch(root: Path) -> None:
    """A rigid-mask type id inside the Replay folder is counted as a mismatch."""
    _, issues = hq.load_videos(root)
    assert issues == {
        "n_videos": len(FILES),
        "unknown_folder": 0,
        "folder_type_mismatch": 1,
        "unknown_type": 0,
    }


def test_hqwmca_taxonomy_complete() -> None:
    """Every type and folder maps to a known group, with both mask kinds unseen."""
    for name in tx.HQWMCA_TYPES.values():
        assert tx.HQWMCA_TYPE_TO_GROUP[name] in tx.ALL_GROUPS
    assert set(tx.HQWMCA_FOLDER_TYPE.values()) <= set(tx.HQWMCA_TYPES)
    unseen = {n for n, g in tx.HQWMCA_TYPE_TO_GROUP.items() if g in tx.UNSEEN_GROUPS}
    assert unseen == {"rigid_mask", "flexible_mask"}


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without videos is an error, not an empty manifest."""
    with pytest.raises(ValueError):
        hq.load_videos(tmp_path)
