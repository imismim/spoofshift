# spoofshift

Code for the master's thesis on face presentation attack detection under varying capture
conditions and attack types: decomposition of the generalisation gap into attack-type shift
and domain shift (protocols P0–P3) for five models (LBP+SVM, MobileNetV2 with binary,
pixel-wise and pseudo-depth supervision, CLIP ViT-B/16 with an adapter).

## Setup

Python 3.10+ (developed on 3.13). Versions in `requirements.txt` are pinned for reproducibility.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dataset locations are set in `configs/paths.yaml`. For machine-specific paths create
`configs/paths.local.yaml` (git-ignored) with the keys you want to override, e.g.

```yaml
celeba_spoof_root: /path/to/CelebA_Spoof
```

## Data preparation: CelebA-Spoof train / val

```bash
# 1. statistics: images and subjects per attack type, 3D masks, capture conditions
python scripts/inventory_celeba_spoof.py

# 2. raw train/val manifest: live + print + replay, subject-disjoint val, per-subject caps
python scripts/build_celeba_train_manifest.py

# 3. RetinaFace face crops (resumable; try --limit 200 first)
python scripts/crop_faces.py --manifest manifests/celeba_spoof/trainval_raw.csv \
    --src-root datasets/CelebA_Spoof --dataset celeba_spoof

# 4. quality checks + contact sheet in reports/
python scripts/check_manifest.py --manifest manifests/celeba_spoof/trainval_crops.csv
```

## Layout

The research itself is carried out in the notebooks: each one explains its steps, runs the
experiment and shows the results. Models and other reusable code live in `spoofshift/`, so the
notebooks stay short and readable.

```
notebooks/    experiment notebooks NN_<topic>.ipynb (one per model, plus analysis)
spoofshift/   library code (taxonomy, dataset readers, preprocessing, models, metrics, results)
scripts/      command-line entry points for data preparation and checks
configs/      YAML configs (paths, data selection, cropping, model parameters)
manifests/    CSV file lists with labels (committed)
inventory/    dataset statistics (committed)
results/      runs.csv with one row per (model, seed, protocol) (committed)
tests/        pytest tests for library code
crops/        face crops (git-ignored: dataset licences forbid redistribution)
reports/      QC reports and contact sheets (git-ignored: contain face images)
cache/        feature caches (git-ignored)
models/       trained weights (git-ignored)
```

## Manifest format

One row per image. Core columns: `dataset, src_path, subject, label (0 bona fide / 1 attack),
spoof_type, group (live / print / replay / paper_mask / mask_3d / other), role (train / val / test)`.
After cropping: `crop_path` (relative to `crops_root`), `status` (only `ok` rows are usable),
detection score, box, landmarks, padding share and IoU with the reference box.
