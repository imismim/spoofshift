"""Build the raw (pre-crop) train/val manifest from the official CelebA-Spoof train split.

Steps:
  1. drop images whose live/spoof label contradicts their folder;
  2. keep bona fide and seen attack groups only (configs/celeba_train.yaml: include_groups);
  3. split subjects into train / val (subject-disjoint);
  4. cap the number of images per subject and group.

Output: manifests/celeba_spoof/trainval_raw.csv (paths relative to the dataset root).

Usage:
    python scripts/build_celeba_train_manifest.py [--config configs/celeba_train.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml
from spoofshift.data.celeba_spoof import drop_label_folder_mismatch, load_labels
from spoofshift.manifests import build_trainval, counts_table


def main() -> None:
    """Build the manifest, save it and print the counts per role and group."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "celeba_train.yaml"
    )
    ap.add_argument("--root", type=Path, default=paths["celeba_spoof_root"])
    ap.add_argument(
        "--out",
        type=Path,
        default=paths["manifests_root"] / "celeba_spoof" / "trainval_raw.csv",
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    df, issues = load_labels(args.root, "train")
    bad = {k: v for k, v in issues.items() if k != "n_entries" and v}
    if bad:
        print(f"WARNING: label issues found: {bad}")

    df, n_dropped = drop_label_folder_mismatch(df)
    if n_dropped:
        print(
            f"Dropping {n_dropped} images whose label contradicts the live/spoof folder"
        )

    df = build_trainval(
        df,
        cfg["include_groups"],
        cfg["val_fraction"],
        cfg["max_per_subject"],
        cfg["seed"],
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    table = counts_table(df, ["role", "group"])
    print(table.to_string(index=False))
    n_train = df.loc[df["role"] == "train", "subject"].nunique()
    n_val = df.loc[df["role"] == "val", "subject"].nunique()
    print(f"\nsubjects: train {n_train}, val {n_val}; images total {len(df)}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
