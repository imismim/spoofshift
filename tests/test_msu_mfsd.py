"""Tests for spoofshift.data.msu_mfsd on empty files with MSU-MFSD names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import msu_mfsd as msu

FILES = [
    "scene01/real/real_client001_android_SD_scene01.mp4",
    "scene01/real/real_client001_laptop_SD_scene01.mov",
    "scene01/attack/attack_client002_laptop_SD_printed_photo_scene01.mov",
    "scene01/attack/attack_client002_android_SD_ipad_video_scene01.mp4",
    "scene01/real/attack_client003_android_SD_iphone_video_scene01.mp4",
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake dataset with empty videos, .face files and subject lists."""
    for rel in FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
        (tmp_path / rel).with_suffix(".face").touch()
    (tmp_path / "train_sub_list.txt").write_text("01\n")
    (tmp_path / "test_sub_list.txt").write_text("02\n")
    return tmp_path


def test_parse_name() -> None:
    """Bona fide and attack names are decoded; inconsistent prefixes are rejected."""
    assert msu.parse_name("real_client001_laptop_SD_scene01.mov") == {
        "client": "001",
        "camera": "laptop",
        "attack": "real",
    }
    a = msu.parse_name("attack_client009_android_SD_iphone_video_scene01.mp4")
    assert a["attack"] == "iphone_video"
    with pytest.raises(ValueError):
        msu.parse_name("real_client001_laptop_SD_ipad_video_scene01.mov")
    with pytest.raises(ValueError):
        msu.parse_name("real_client001_laptop_SD_scene01.face")


def test_load_videos(root: Path) -> None:
    """Groups, cameras and official splits; .face files are skipped."""
    df, issues = msu.load_videos(root)
    assert len(df) == len(FILES)
    by = df.set_index("src_path")
    assert by.loc[FILES[0], "group"] == tx.LIVE
    assert by.loc[FILES[0], "official_split"] == "train"
    assert by.loc[FILES[1], "camera"] == "laptop"
    assert by.loc[FILES[2], "group"] == tx.PRINT
    assert by.loc[FILES[2], "official_split"] == "test"
    assert by.loc[FILES[3], "group"] == tx.REPLAY
    assert by.loc[FILES[3], "subject"] == "msu_002"
    assert issues == {
        "n_videos": 5,
        "label_vs_folder_mismatch": 1,
        "client_without_split": 1,
    }


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without videos is an error."""
    (tmp_path / "scene01" / "real").mkdir(parents=True)
    (tmp_path / "scene01" / "attack").mkdir()
    with pytest.raises(ValueError):
        msu.load_videos(tmp_path)
