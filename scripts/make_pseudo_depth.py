"""Compute pseudo-depth maps with Depth Anything V2 for the crops of a manifest.

Only crops of the groups in configs/depth.yaml (bona fide) with ``status == "ok"`` are
processed; attacks get an all-zero target in M3b. ``--groups`` overrides the groups, e.g.
to compute maps for the 3DMAD masks when validating pseudo-depth. Maps are written to
<cache_root>/depth/<crop_path>.npy; existing maps are skipped, so an interrupted run resumes.

Usage:
    python scripts/make_pseudo_depth.py --manifest manifests/celeba_spoof/trainval_crops.csv \
        [--limit 50] [--device mps]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml, resolve_path
from spoofshift.depth import DepthEstimator, depth_file, save_depth
from spoofshift.preprocess.pipeline import batched
from spoofshift.train.loop import torch_device


def main() -> None:
    """Predict and store the depth maps that are still missing."""
    paths = load_paths()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "depth.yaml")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--limit", type=int, default=None, help="process at most N crops")
    ap.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="override the groups of the config, e.g. live mask_3d for validation",
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    depth_root = paths["cache_root"] / "depth"

    df = pd.read_csv(resolve_path(args.manifest))
    groups = args.groups or cfg["groups"]
    df = df[(df["status"] == "ok") & df["group"].isin(groups)]
    todo = [p for p in df["crop_path"] if not depth_file(depth_root, p).is_file()]
    if args.limit:
        todo = todo[: args.limit]
    device = torch_device(args.device)
    print(f"{len(df)} crops in groups {groups}; {len(todo)} to process on {device}")
    if not todo:
        return

    estimator = DepthEstimator(cfg["model"], device)
    t0 = time.time()
    with tqdm(total=len(todo), unit="img") as bar:
        for batch in batched(todo, int(cfg["batch_size"])):
            images = [
                cv2.cvtColor(
                    cv2.imread(str(paths["crops_root"] / p)), cv2.COLOR_BGR2RGB
                )
                for p in batch
            ]
            for p, depth in zip(batch, estimator.predict(images)):
                save_depth(depth_file(depth_root, p), depth, int(cfg["store_size"]))
            bar.update(len(batch))
    print(f"{len(todo) / (time.time() - t0):.1f} img/s; maps in {depth_root}")


if __name__ == "__main__":
    main()
