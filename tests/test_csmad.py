"""Tests for spoofshift.data.csmad on empty files with CSMAD names."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import taxonomy as tx
from spoofshift.data import csmad as cs

FILES = [
    "bonafide/A/A_gen_i0_061.h5",
    "bonafide/B/B_genglasses_i2_070.h5",
    "attack/WEAR/A/E_atk_A1_i0_001.h5",
    "attack/STAND/F/Mask_atk_F1_i3_044.h5",
    "attack/WEAR/C/Mask_atk_C1_i0_017.h5",
    "attack/WEAR/D/E_atk_C2_i1_020.h5",
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A fake dataset with empty recordings and a mask photo."""
    for rel in FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    (tmp_path / "bonafide" / "A" / "DSCN3115.JPG").touch()
    return tmp_path


def test_parse_name() -> None:
    """Bona fide and attack names give the identity shown, presenter and light."""
    assert cs.parse_name("B_genglasses_i2_070.h5") == {
        "identity": "B",
        "presenter": "",
        "light": "2",
        "glasses": "1",
        "kind": "live",
    }
    a = cs.parse_name("E_atk_A1_i0_001.h5")
    assert (a["identity"], a["presenter"], a["kind"]) == ("A", "E", "flexible_mask")
    assert cs.parse_name("Mask_atk_F1_i3_044.h5")["presenter"] == "Mask"
    with pytest.raises(ValueError):
        cs.parse_name("DSCN3115.JPG")


def test_load_videos(root: Path) -> None:
    """Groups, subjects, support and the three consistency counters."""
    df, issues = cs.load_videos(root)
    assert len(df) == len(FILES)
    by = df.set_index("src_path")
    assert by.loc[FILES[0], "group"] == tx.LIVE
    assert by.loc[FILES[1], "glasses"] == 1
    assert by.loc[FILES[2], "group"] == tx.MASK_3D
    assert by.loc[FILES[2], "subject"] == "csmad_A"
    assert by.loc[FILES[2], "presenter"] == "csmad_E"
    assert by.loc[FILES[2], "support"] == "wear"
    assert by.loc[FILES[3], "support"] == "stand"
    assert issues == {
        "n_videos": 6,
        "label_vs_folder_mismatch": 0,
        "identity_vs_folder_mismatch": 1,
        "presenter_vs_support_mismatch": 1,
    }


def test_load_videos_empty_root(tmp_path: Path) -> None:
    """A root without recordings is an error."""
    with pytest.raises(ValueError):
        cs.load_videos(tmp_path)
