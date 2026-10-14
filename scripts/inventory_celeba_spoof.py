"""Read-only statistical inventory of CelebA-Spoof.

Answers the questions needed before building protocols:
  * how many images / subjects per spoof type and group in train and test;
  * how many 3D-mask images and subjects there are (decides whether P1 is feasible);
  * whether 3D masks were captured under different conditions than 2D attacks.

Usage:
    python scripts/inventory_celeba_spoof.py [--root PATH] [--check-files]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import load_paths
from spoofshift.data.celeba_spoof import (
    conditions_by_group,
    load_labels,
    mask3d_per_subject,
    missing_files,
)
from spoofshift.manifests import counts_table


def main() -> None:
    """Parse arguments, load both official splits and write the inventory files."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=paths["celeba_spoof_root"],
        help="CelebA-Spoof root folder",
    )
    ap.add_argument(
        "--out", type=Path, default=paths["inventory_root"] / "celeba_spoof"
    )
    ap.add_argument(
        "--check-files",
        action="store_true",
        help="also verify that every labelled image exists (slow)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames, issues = [], {}
    for split in ("train", "test"):
        df, iss = load_labels(args.root, split)
        if args.check_files:
            iss["missing_files"] = len(missing_files(args.root, df))
        frames.append(df)
        issues[split] = iss
    df = pd.concat(frames, ignore_index=True)

    total = df.assign(official_split="total")
    both = pd.concat([df, total], ignore_index=True)

    by_type = counts_table(both, ["official_split", "spoof_type"])
    by_group = counts_table(both, ["official_split", "group"])
    by_type.to_csv(args.out / "counts_by_type.csv", index=False)
    by_group.to_csv(args.out / "counts_by_group.csv", index=False)

    per_subject = mask3d_per_subject(df)
    per_subject.to_csv(args.out / "mask3d_details.csv", index=False)
    cond = conditions_by_group(df)
    cond.to_csv(args.out / "conditions_by_group.csv", index=False)

    summary = render_summary(issues, by_group, by_type, per_subject, cond)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved to {args.out}")


def render_summary(
    issues: dict[str, dict],
    by_group: pd.DataFrame,
    by_type: pd.DataFrame,
    per_subject: pd.DataFrame,
    cond: pd.DataFrame,
) -> str:
    """Build the human-readable Markdown summary of the inventory.

    Args:
        issues: Data-quality counters per official split.
        by_group: Images and subjects per (split, group).
        by_type: Images and subjects per (split, spoof type).
        per_subject: Output of ``mask3d_per_subject``.
        cond: Output of ``conditions_by_group``.

    Returns:
        The Markdown text.
    """
    lines = ["# CelebA-Spoof inventory", ""]
    lines += ["## Data quality", ""]
    for split, iss in issues.items():
        lines.append(
            f"- **{split}**: " + ", ".join(f"{k} = {v}" for k, v in iss.items())
        )
    lines += [
        "",
        "## Images and subjects by group",
        "",
        by_group.to_markdown(index=False),
        "",
    ]
    lines += [
        "## Images and subjects by spoof type",
        "",
        by_type.to_markdown(index=False),
        "",
    ]
    lines += ["## 3D masks", ""]
    for split in ("train", "test"):
        s = per_subject[per_subject["official_split"] == split]
        if len(s):
            q = s["n_mask3d_images"].describe()
            lines.append(
                f"- **{split}**: {int(s['n_mask3d_images'].sum())} images, {len(s)} subjects; "
                f"images per subject min/median/max = {int(q['min'])}/{int(q['50%'])}/{int(q['max'])}; "
                f"subjects that also have live images: {int((s['n_live_images'] > 0).sum())}"
            )
        else:
            lines.append(f"- **{split}**: no 3D-mask images")
    lines += ["", "## Capture conditions of attacks (share within group)", ""]
    pivot = cond.pivot_table(
        index=["illumination", "environment"],
        columns="group",
        values="share_within_group",
        fill_value=0,
    ).round(3)
    lines += [pivot.to_markdown(), ""]

    return "\n".join(lines)


if __name__ == "__main__":
    main()
