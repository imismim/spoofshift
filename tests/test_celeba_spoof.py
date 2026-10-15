"""Tests for spoofshift.data.celeba_spoof on a tiny synthetic label file."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from spoofshift.data import celeba_spoof as cs


def _vec(spoof_type: int, illumination: int, environment: int, label: int) -> list[int]:
    """Build a 44-element CelebA-Spoof label vector."""
    return [0] * 40 + [spoof_type, illumination, environment, label]


LABELS = {
    "Data/train/1/live/a.jpg": _vec(0, 0, 0, 0),
    "Data/train/1/live/b.jpg": _vec(0, 0, 0, 0),
    "Data/train/1/spoof/c.jpg": _vec(10, 1, 1, 1),
    "Data/train/2/spoof/d.jpg": _vec(1, 2, 2, 1),
    "Data/train/2/spoof/e.jpg": _vec(7, 1, 1, 1),
    "Data/train/3/spoof/f.jpg": _vec(10, 4, 2, 1),
    "Data/train/3/live/g.jpg": _vec(3, 0, 0, 0),
    "Data/train/3/spoof/h.jpg": _vec(99, 1, 1, 1),
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Write the synthetic train labels and create image files for all but one entry."""
    label_dir = tmp_path / cs.LABEL_DIR
    label_dir.mkdir(parents=True)
    (label_dir / "train_label.json").write_text(json.dumps(LABELS))
    for rel in list(LABELS)[:-1]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    return tmp_path


@pytest.fixture
def labels(root: Path) -> tuple[pd.DataFrame, dict]:
    """Labels of the synthetic train split."""
    return cs.load_labels(root, "train")


def test_load_labels_parses_rows(labels: tuple[pd.DataFrame, dict]) -> None:
    """Subject, folder, spoof type, group, conditions and label are decoded."""
    df, _ = labels
    row = df.set_index("src_path").loc["Data/train/1/spoof/c.jpg"]
    assert row["dataset"] == "celeba_spoof"
    assert row["official_split"] == "train"
    assert row["subject"] == "celeba_1"
    assert row["folder"] == "spoof"
    assert row["spoof_type"] == "mask_3d"
    assert row["group"] == "mask_3d"
    assert row["illumination"] == "normal"
    assert row["environment"] == "indoor"
    assert row["label"] == 1
    groups = df.set_index("src_path")["group"]
    assert groups["Data/train/2/spoof/d.jpg"] == "print"
    assert groups["Data/train/2/spoof/e.jpg"] == "replay"


def test_load_labels_unknown_type(labels: tuple[pd.DataFrame, dict]) -> None:
    """An unknown spoof-type code is kept and mapped to the 'other' group."""
    df, _ = labels
    row = df.set_index("src_path").loc["Data/train/3/spoof/h.jpg"]
    assert row["spoof_type"] == "unknown_99"
    assert row["group"] == "other"


def test_load_labels_issues(labels: tuple[pd.DataFrame, dict]) -> None:
    """Data-quality counters flag the inconsistent and unknown entries."""
    _, issues = labels
    assert issues == {
        "n_entries": len(LABELS),
        "label_vs_folder_mismatch": 0,
        "live_label_with_spoof_type": 1,
        "spoof_label_with_live_type": 0,
        "unknown_spoof_type": 1,
    }


def test_missing_files(root: Path, labels: tuple[pd.DataFrame, dict]) -> None:
    """Only the entry without an image file is reported."""
    df, _ = labels
    assert cs.missing_files(root, df) == ["Data/train/3/spoof/h.jpg"]


def test_mask3d_per_subject(labels: tuple[pd.DataFrame, dict]) -> None:
    """3D-mask images are counted per subject together with live images."""
    df, _ = labels
    out = cs.mask3d_per_subject(df).set_index("subject")
    assert out.loc["celeba_1", "n_mask3d_images"] == 1
    assert out.loc["celeba_1", "n_live_images"] == 2
    assert out.loc["celeba_3", "n_live_images"] == 0
    assert set(out.index) == {"celeba_1", "celeba_3"}


def test_conditions_by_group_shares_sum_to_one(
    labels: tuple[pd.DataFrame, dict],
) -> None:
    """Live images are excluded and shares sum to one inside each group."""
    df, _ = labels
    cond = cs.conditions_by_group(df)
    assert "live" not in set(cond["group"])
    sums = cond.groupby("group")["share_within_group"].sum()
    assert sums.to_numpy() == pytest.approx(1.0)
    mask = cond[cond["group"] == "mask_3d"]
    assert mask["n_images"].sum() == 2


def test_drop_label_folder_mismatch() -> None:
    """Rows whose label disagrees with the folder are dropped and counted."""
    df = pd.DataFrame(
        {
            "label": [0, 1, 1, 0],
            "folder": ["live", "spoof", "live", "spoof"],
        }
    )
    kept, n = cs.drop_label_folder_mismatch(df)
    assert n == 2
    assert list(kept.index) == [0, 1]
