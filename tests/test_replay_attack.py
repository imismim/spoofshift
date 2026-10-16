"""Tests for spoofshift.data.replay_attack on empty files with Replay-Attack names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import replay_attack as ra

FILES = [
    "train/real/client001_session01_webcam_authenticate_adverse_1.mov",
    "devel/attack/fixed/attack_print_client003_session01_highdef_photo_controlled.mov",
    "test/attack/hand/attack_mobile_client009_session01_mobile_video_adverse.mov",
    "test/attack/hand/attack_highdef_client009_session01_highdef_photo_adverse.mov",
    "test/real/attack_highdef_client009_session01_highdef_video_adverse.mov",
    "enroll/train/client001_session01_webcam_enroll_adverse.mov",
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake dataset with empty video files."""
    for rel in FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    return tmp_path


def test_parse_name_real_and_attack() -> None:
    """Bona fide and attack names are decoded."""
    real = ra.parse_name("client001_session01_webcam_authenticate_adverse_1.mov")
    assert real == {
        "client": "001",
        "session": "01",
        "light": "adverse",
        "take": "1",
        "instrument": "real",
    }
    attack = ra.parse_name(
        "attack_mobile_client009_session01_mobile_video_controlled.mov"
    )
    assert attack["instrument"] == "mobile"
    assert attack["medium"] == "video"
    assert attack["light"] == "controlled"


def test_parse_name_rejects_enroll() -> None:
    """Enrolment videos do not belong to the PAD protocol."""
    with pytest.raises(ValueError):
        ra.parse_name("client001_session01_webcam_enroll_adverse.mov")


def test_load_videos(root: Path) -> None:
    """Rows of all splits except enroll, with groups and support from the path."""
    df, issues = ra.load_videos(root)
    assert len(df) == 5
    by = df.set_index("src_path")
    assert by.loc[FILES[0], "group"] == tx.LIVE
    assert by.loc[FILES[0], "support"] == ""
    assert by.loc[FILES[1], "group"] == tx.PRINT
    assert by.loc[FILES[1], "support"] == "fixed"
    assert by.loc[FILES[1], "spoof_type"] == "print_photo"
    assert by.loc[FILES[2], "group"] == tx.REPLAY
    assert by.loc[FILES[3], "spoof_type"] == "highdef_photo"
    assert by.loc[FILES[2], "subject"] == "replay_009"
    assert set(df["official_split"]) == {"train", "devel", "test"}
    assert issues == {"n_videos": 5, "label_vs_folder_mismatch": 1}


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without videos is an error, not an empty manifest."""
    with pytest.raises(ValueError):
        ra.load_videos(tmp_path)
