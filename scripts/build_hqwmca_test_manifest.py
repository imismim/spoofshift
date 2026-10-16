"""Build the raw (pre-crop) frame manifest of HQ-WMCA RGB for the protocols P2 and P3.

Steps:
  1. list all videos and decode their attack type from the file names;
  2. keep bona fide, seen (print, replay) and unseen (mask_3d) groups
     (configs/hq_wmca_test.yaml);
  3. sample frames uniformly from every video (configs/video.yaml).

The manifest is cropped once (scripts/crop_faces.py reads the frames from the videos) and
later split into P2 (live + print + replay) and P3 (the same live + mask_3d).

Output: manifests/hq_wmca/test_raw.csv (src_path relative to the dataset root, plus frame).

Usage:
    python scripts/build_hqwmca_test_manifest.py [--root datasets/HQ_WMCA]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml
from spoofshift.data.hq_wmca import load_videos
from spoofshift.data.video import count_frames
from spoofshift.manifests import build_video_test, counts_table


def main() -> None:
    """Build the frame manifest, save it and print the counts per group."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "hq_wmca_test.yaml"
    )
    ap.add_argument(
        "--video-config", type=Path, default=REPO_ROOT / "configs" / "video.yaml"
    )
    ap.add_argument("--root", type=Path, default=paths["hq_wmca_root"])
    ap.add_argument(
        "--out",
        type=Path,
        default=paths["manifests_root"] / "hq_wmca" / "test_raw.csv",
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    k = int(load_yaml(args.video_config)["frames_per_video"])

    df, issues = load_videos(args.root)
    bad = {key: v for key, v in issues.items() if key != "n_videos" and v}
    if bad:
        print(f"WARNING: issues found: {bad}")

    n_frames = df["src_path"].map(lambda p: count_frames(args.root / p))
    empty = int((n_frames == 0).sum())
    if empty:
        print(f"WARNING: {empty} videos could not be opened and are skipped")

    out = build_video_test(df, cfg["include_groups"], n_frames, k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    table = counts_table(out, ["group"])
    table["n_videos"] = out.groupby("group")["video"].nunique().to_numpy()
    print(table.to_string(index=False))
    print(f"\n{k} frames per video; frames total {len(out)}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
