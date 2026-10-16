"""Build the raw (pre-crop) frame manifest of a test-only video dataset.

Steps:
  1. list all videos with the dataset's reader (spoofshift.data.VIDEO_READERS);
  2. keep the groups of configs/test_sets.yaml for this source;
  3. sample frames uniformly from every video (configs/video.yaml).

The manifest is cropped once (scripts/crop_faces.py reads the frames from the videos) and
then split into protocols by scripts/make_protocols.py.

Output: manifests/<source>/test_raw.csv (src_path relative to the dataset root, plus frame).

Usage:
    python scripts/build_video_test_manifest.py --source hq_wmca
    python scripts/build_video_test_manifest.py --source replay_attack
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml
from spoofshift.data import VIDEO_READERS
from spoofshift.data.video import count_frames
from spoofshift.manifests import build_video_test, counts_table


def main() -> None:
    """Build the frame manifest of one source, save it and print the counts per group."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", required=True, choices=sorted(VIDEO_READERS))
    ap.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs" / "test_sets.yaml"
    )
    ap.add_argument(
        "--video-config", type=Path, default=REPO_ROOT / "configs" / "video.yaml"
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)[args.source]
    k = int(load_yaml(args.video_config)["frames_per_video"])
    root = paths[cfg["root"]]
    out_csv = args.out or paths["manifests_root"] / args.source / "test_raw.csv"

    df, issues = VIDEO_READERS[args.source](root)
    bad = {key: v for key, v in issues.items() if key != "n_videos" and v}
    if bad:
        print(f"WARNING: issues found: {bad}")

    n_frames = df["src_path"].map(lambda p: count_frames(root / p))
    empty = int((n_frames == 0).sum())
    if empty:
        print(f"WARNING: {empty} videos could not be opened and are skipped")

    out = build_video_test(df, cfg["include_groups"], n_frames, k)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    table = counts_table(out, ["group"])
    table["n_videos"] = out.groupby("group")["video"].nunique().to_numpy()
    print(table.to_string(index=False))
    print(f"\n{k} frames per video; frames total {len(out)}")
    print(f"Saved to {out_csv}")


if __name__ == "__main__":
    main()
