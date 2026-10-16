"""Detect faces with RetinaFace and save square face crops for every image in a raw manifest.

The script is dataset-agnostic: it reads `src_path` (relative to --src-root) from the input
manifest and writes crops to <crops_root>/<dataset>/<src_path with new extension>.
For video datasets the manifest has a `frame` column (see spoofshift.data.video): the frame
is read from the video and saved as <video without extension>_f<frame, 3 digits>.<ext>.
Crop parameters come from configs/crop.yaml, shared by all datasets.
The output manifest repeats all input columns and adds:
  crop_path (relative to crops_root), status (ok / no_face / read_error / write_error),
  det_score, n_faces, det_x1, det_y1, det_x2, det_y2, kps (10 numbers: 5 landmarks x,y),
  pad_fraction, ref_iou.
`ref_iou` is the IoU with the box shipped with CelebA-Spoof (quality control only; empty otherwise).

Interrupted runs resume automatically: rows already present in any <out>.partial*.csv,
including those of earlier single-process runs, are skipped.
The work can be split between several processes or machines with --num-shards / --shard;
each shard writes its own partial file, the last one to finish writes the final manifest
in the original row order.

Usage:
    python scripts/crop_faces.py --manifest manifests/celeba_spoof/trainval_raw.csv \
        --src-root datasets/CelebA_Spoof --dataset celeba_spoof [--batch-size 16]
    python scripts/crop_faces.py ... --benchmark 200 --device mps --batch-size 16
        (speed test only, writes nothing)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spoofshift.config import REPO_ROOT, load_paths, load_yaml, resolve_path
from spoofshift.preprocess.face_crop import FaceDetector
from spoofshift.preprocess.pipeline import (
    CROP_COLUMNS,
    batched,
    crop_record,
    iter_images,
    merge_partials,
    row_keys,
    shard_rows,
)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="raw manifest with a src_path column",
    )
    ap.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="dataset root that src_path is relative to",
    )
    ap.add_argument(
        "--dataset", required=True, help="name of the output sub-folder in crops_root"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output manifest (default: <manifest>_crops.csv)",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "crop.yaml",
        help="YAML with the crop parameters",
    )
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument(
        "--batch-size", type=int, default=16, help="images per detector call"
    )
    ap.add_argument(
        "--io-threads",
        type=int,
        default=8,
        help="threads for reading images ahead of detection",
    )
    ap.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="split the work into N independent parts",
    )
    ap.add_argument(
        "--shard",
        type=int,
        default=0,
        help="which part (0..N-1) this process handles",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process only the first N rows (for a quick test)",
    )
    ap.add_argument(
        "--benchmark",
        type=int,
        default=None,
        help="only measure detection speed on N images, write nothing",
    )
    args = ap.parse_args()
    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, --num-shards)")
    return args


def benchmark(
    df: pd.DataFrame,
    detector: FaceDetector,
    src_root: Path,
    n: int,
    batch_size: int,
    io_threads: int,
    max_size: int,
) -> None:
    """Print the detection speed on ``n`` random images; the first batch is a warm-up."""
    rows = df.sample(n=min(n, len(df)), random_state=0).to_dict("records")
    images = [
        img
        for _, img in iter_images(rows, src_root, io_threads, ahead=64)
        if img is not None
    ]
    detector.detect_batch(images[:batch_size], max_size)
    t0 = time.time()
    for start in range(0, len(images), batch_size):
        detector.detect_batch(images[start : start + batch_size], max_size)
    dt = time.time() - t0
    print(
        f"RetinaFace on {detector.device}, batch {batch_size}: "
        f"{len(images) / dt:.1f} img/s ({len(images)} images)"
    )


def main() -> None:
    """Crop the faces of one shard of a manifest and write the final manifest when complete."""
    args = parse_args()
    paths = load_paths()
    cfg = load_yaml(args.config)
    max_size = int(cfg["detect_max_size"])
    manifest = resolve_path(args.manifest)
    src_root = resolve_path(args.src_root)
    out_root = paths["crops_root"] / args.dataset
    out_csv = (
        resolve_path(args.out)
        if args.out
        else manifest.with_name(manifest.stem.replace("_raw", "") + "_crops.csv")
    )
    shard_tag = "" if args.num_shards == 1 else f".s{args.shard}of{args.num_shards}"
    partial = out_csv.with_name(out_csv.stem + f".partial{shard_tag}.csv")

    def all_partials() -> list[Path]:
        """Partial manifests of all shards, in name order."""
        return sorted(out_csv.parent.glob(out_csv.stem + ".partial*.csv"))

    df = pd.read_csv(manifest)
    if args.limit:
        df = df.head(args.limit)

    detector = FaceDetector(
        network=cfg["detector"], device=args.device, threshold=cfg["threshold"]
    )

    if args.benchmark:
        benchmark(
            df,
            detector,
            src_root,
            args.benchmark,
            args.batch_size,
            args.io_threads,
            max_size,
        )
        return

    key_columns = ["src_path", "frame"] if "frame" in df.columns else ["src_path"]
    done: set[str] = set()
    for pf in all_partials():
        done |= set(row_keys(pd.read_csv(pf, usecols=key_columns)))
    if done:
        print(f"Resuming: {len(done)} rows already processed")
    mine = shard_rows(df, args.num_shards, args.shard)
    todo = mine[~row_keys(mine).isin(done)]
    print(
        f"Detector: RetinaFace-{cfg['detector']} on {detector.device}, "
        f"batch {args.batch_size}; shard {args.shard + 1}/{args.num_shards}: "
        f"{len(todo)} images to process -> {out_root}"
    )

    columns = list(df.columns) + [c for c in CROP_COLUMNS if c not in df.columns]
    write_header = not partial.exists()
    partial.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = todo.to_dict("records")
    with (
        open(partial, "a", newline="", encoding="utf-8") as f,
        tqdm(total=len(rows), unit="img") as bar,
    ):
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        stream = iter_images(rows, src_root, args.io_threads, ahead=4 * args.batch_size)
        for batch in batched(stream, args.batch_size):
            valid = [img for _, img in batch if img is not None]
            detections = iter(detector.detect_batch(valid, max_size) if valid else [])
            for row, image in batch:
                faces = next(detections) if image is not None else None
                row.update(
                    crop_record(
                        faces,
                        image,
                        row["src_path"],
                        src_root,
                        out_root,
                        cfg,
                        frame=row.get("frame"),
                    )
                )
                writer.writerow(row)
            f.flush()
            bar.update(len(batch))

    print(f"Shard finished in {(time.time() - t0) / 60:.1f} min")
    result = merge_partials([pd.read_csv(pf) for pf in all_partials()], df)
    if result is None:
        print(
            "Some images are still being processed by other shards; the final manifest "
            "is written when the last shard finishes (or re-run any shard)."
        )
        return
    result.to_csv(out_csv, index=False)
    print(f"Status: {result['status'].value_counts().to_dict()}")
    print(f"Manifest with crops: {out_csv}")
    print("Next: python scripts/check_manifest.py --manifest", out_csv)


if __name__ == "__main__":
    main()
