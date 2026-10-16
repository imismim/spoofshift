"""Tests for spoofshift.qc on synthetic manifests and plain-colour crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spoofshift import qc


def test_failure_by_group() -> None:
    """Failures are counted per group over all rows."""
    df = pd.DataFrame(
        {
            "group": ["live", "live", "print", "print", "print", "print"],
            "status": ["ok", "ok", "ok", "no_face", "read_error", "ok"],
        }
    )
    out = qc.failure_by_group(df).set_index("group")
    assert out.loc["live", "failure_rate"] == 0.0
    assert out.loc["print", "n"] == 4
    assert out.loc["print", "failed"] == 2
    assert out.loc["print", "failure_rate"] == 0.5


def _ok(with_ref: bool) -> pd.DataFrame:
    """Usable rows of two groups with known detection statistics."""
    return pd.DataFrame(
        {
            "group": ["live"] * 4 + ["print"] * 2,
            "det_score": [0.9, 0.95, 0.99, 1.0, 0.8, 1.0],
            "n_faces": [1, 2, 1, 1, 1, 1],
            "pad_fraction": [0.0, 0.0, 0.1, 0.0, 0.2, 0.3],
            "ref_iou": [0.9, 0.4, 0.8, 0.7, 0.3, 0.6] if with_ref else [np.nan] * 6,
        }
    )


def test_detection_quality_with_reference() -> None:
    """Column names follow the parameters and the values are per group."""
    out = qc.detection_quality(_ok(True), 0.05, 0.5).set_index("group")
    assert list(out.columns) == [
        "det_score_p05",
        "multi_face_share",
        "padded_share",
        "ref_iou_median",
        "ref_iou_below_0.5",
    ]
    assert out.loc["live", "multi_face_share"] == 0.25
    assert out.loc["print", "padded_share"] == 1.0
    assert out.loc["live", "ref_iou_median"] == 0.75
    assert out.loc["print", "ref_iou_below_0.5"] == 0.5
    assert out.loc["live", "det_score_p05"] == pytest.approx(0.908, abs=1e-3)


def test_detection_quality_without_reference() -> None:
    """Without reference boxes the IoU columns are left out."""
    out = qc.detection_quality(_ok(False), 0.1, 0.5)
    assert "det_score_p10" in out.columns
    assert not any(c.startswith("ref_iou") for c in out.columns)


def test_contact_sheet_layout(tmp_path: Path) -> None:
    """One labelled row per group; crops are pasted below the label, left to right."""
    colours = {"live": (255, 0, 0), "print": (0, 0, 255)}
    rows = []
    for group, colour in colours.items():
        for i in range(3):
            rel = f"{group}_{i}.png"
            Image.new("RGB", (40, 40), colour).save(tmp_path / rel)
            rows.append({"group": group, "crop_path": rel})
    sheet = qc.contact_sheet(pd.DataFrame(rows), tmp_path, per_group=4, seed=0, tile=10)
    row_h = 10 + qc.LABEL_HEIGHT
    assert sheet.size == (40, 2 * row_h)
    assert sheet.getpixel((5, qc.LABEL_HEIGHT + 5)) == colours["live"]
    assert sheet.getpixel((25, row_h + qc.LABEL_HEIGHT + 5)) == colours["print"]
    assert sheet.getpixel((35, qc.LABEL_HEIGHT + 5)) == (255, 255, 255)


def test_report_dir_separates_datasets(tmp_path: Path) -> None:
    """Equally named manifests of two datasets get different report folders."""
    a = qc.report_dir(tmp_path, Path("manifests/celeba_spoof/test_crops.csv"))
    b = qc.report_dir(tmp_path, Path("manifests/hq_wmca/test_crops.csv"))
    assert a == tmp_path / "celeba_spoof" / "test_crops"
    assert a != b
