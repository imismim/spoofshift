"""Build the raw (pre-crop) test manifest from the official CelebA-Spoof test split.

Steps:
  1. drop images whose live/spoof label contradicts their folder;
  2. keep bona fide, seen (print, replay) and unseen (mask_3d) groups (configs/celeba_test.yaml);
  3. drop subjects that appear in the train/val manifest;
  4. cap the number of images per subject and group.

The manifest is cropped once and later split into the paired protocols P0 (live + print +
replay) and P1 (the same live + mask_3d).

Output: manifests/celeba_spoof/test_raw.csv (paths relative to the dataset root).

Usage:
    python scripts/build_celeba_test_manifest.py [--config configs/celeba_test.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml
from spoofshift.data.celeba_spoof import drop_label_folder_mismatch, load_labels
from spoofshift.manifests import build_test, counts_table


def main() -> None:
    """Build the test manifest, save it and print the counts per group."""
    paths = load_paths()
    manifests = paths["manifests_root"] / "celeba_spoof"
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "celeba_test.yaml"
    )
    ap.add_argument("--root", type=Path, default=paths["celeba_spoof_root"])
    ap.add_argument("--trainval", type=Path, default=manifests / "trainval_raw.csv")
    ap.add_argument("--out", type=Path, default=manifests / "test_raw.csv")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    df, issues = load_labels(args.root, "test")
    bad = {k: v for k, v in issues.items() if k != "n_entries" and v}
    if bad:
        print(f"WARNING: label issues found: {bad}")
    df, n_dropped = drop_label_folder_mismatch(df)
    if n_dropped:
        print(
            f"Dropping {n_dropped} images whose label contradicts the live/spoof folder"
        )

    trainval_subjects = set(pd.read_csv(args.trainval, usecols=["subject"])["subject"])
    df, dropped = build_test(
        df,
        cfg["include_groups"],
        cfg["max_per_subject"],
        cfg["seed"],
        trainval_subjects,
    )
    print(f"Dropped {len(dropped)} subjects that are also in train/val: {dropped}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(counts_table(df, ["group"]).to_string(index=False))
    print(f"\nsubjects {df['subject'].nunique()}; images total {len(df)}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
