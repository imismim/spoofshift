"""Tests for spoofshift.data.threedmad on empty files with 3DMAD names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import threedmad as mad


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake dataset with one recording per session and an unknown session."""
    data = tmp_path / "Data"
    data.mkdir()
    for name in ["01_01_01.hdf5", "01_02_05.hdf5", "01_03_02.hdf5", "02_04_01.hdf5"]:
        (data / name).touch()
    (data / "notes.txt").touch()
    return tmp_path


def test_parse_name() -> None:
    """Subject, session and video are decoded as integers."""
    assert mad.parse_name("17_03_05.hdf5") == {"subject": 17, "session": 3, "video": 5}
    with pytest.raises(ValueError):
        mad.parse_name("17_03_05_C.avi")


def test_load_videos(root: Path) -> None:
    """Sessions 1 and 2 are bona fide, session 3 is a rigid mask of the same subject."""
    df, issues = mad.load_videos(root)
    by = df.set_index("src_path")
    assert by.loc["Data/01_01_01.hdf5", "group"] == tx.LIVE
    assert by.loc["Data/01_02_05.hdf5", "label"] == 0
    assert by.loc["Data/01_03_02.hdf5", "group"] == tx.MASK_3D
    assert by.loc["Data/01_03_02.hdf5", "spoof_type"] == "rigid_mask"
    assert by.loc["Data/01_03_02.hdf5", "subject"] == "3dmad_01"
    assert issues == {"n_videos": 4, "unknown_session": 1}


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without recordings is an error."""
    (tmp_path / "Data").mkdir()
    with pytest.raises(ValueError):
        mad.load_videos(tmp_path)
