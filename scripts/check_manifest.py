"""Quality checks for a manifest with face crops.

Reports:
  * images and subjects per role and group (usable crops only);
  * subject overlap between roles (must be zero);
  * detection failure rate per group (a group-dependent failure rate would bias the data);
  * detection score, padding and IoU with the reference box (CelebA-Spoof only);
  * a contact sheet of random crops per group for visual inspection.

The report goes to <reports_root>/<manifest folder>/<manifest name>/ (git-ignored: the
sheet shows faces).
Thresholds and sheet layout come from configs/check.yaml.

Usage:
    python scripts/check_manifest.py --manifest manifests/celeba_spoof/trainval_crops.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml, resolve_path
from spoofshift.manifests import counts_table, subject_overlap
from spoofshift.qc import (
    contact_sheet,
    detection_quality,
    failure_by_group,
    report_dir,
)


def main() -> None:
    """Write check.md and contact_sheet.png for one manifest and print the report."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "check.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    manifest = resolve_path(args.manifest)
    df = pd.read_csv(manifest)
    ok = df[df["status"] == "ok"]
    role_col = "role" if "role" in df.columns else None
    out_dir = report_dir(paths["reports_root"], manifest)
    lines = [f"# Check: {manifest.name}", ""]

    by = [role_col, "group"] if role_col else ["group"]
    lines += ["## Usable crops", "", counts_table(ok, by).to_markdown(index=False), ""]

    if role_col:
        overlap = subject_overlap(ok, role_col)
        lines += ["## Subject overlap between roles (must be 0)", ""]
        lines += [f"- {a} / {b}: {n}" for (a, b), n in overlap.items()] or [
            "- single role"
        ]
        lines.append("")

    fail = failure_by_group(df)
    lines += ["## Detection failures by group", "", fail.to_markdown(index=False), ""]
    status = ", ".join(f"{k} = {v}" for k, v in df["status"].value_counts().items())
    lines += ["Status counts: " + status, ""]

    stats = detection_quality(ok, cfg["det_score_quantile"], cfg["ref_iou_min"])
    lines += [
        "## Detection quality by group",
        "",
        stats.to_markdown(index=False),
        "",
    ]

    sheet_cfg = cfg["contact_sheet"]
    sheet_path = out_dir / "contact_sheet.png"
    sheet = contact_sheet(
        ok,
        paths["crops_root"],
        sheet_cfg["per_group"],
        sheet_cfg["seed"],
        sheet_cfg["tile"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path)
    lines += [f"Contact sheet: {sheet_path}", ""]

    text = "\n".join(lines)
    (out_dir / "check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
