# spoofshift — development plan

One feature at a time, on `dev`, each commit approved (skill `commit-approval`).
`[x]` done and committed, `[~]` code exists but is not committed yet, `[ ]` open.
Experiment freeze: 1 November 2026.

## Stage 0 — commit existing work

- [x] `chore: stop tracking .DS_Store` (`git rm --cached .DS_Store`)
- [x] `chore: extend gitignore for data artefacts and secrets`
- [x] decide on `main.py` (unrelated to the thesis: move out of the repo or ignore)
- [x] `chore: add requirements and README`
- [x] `docs: add CLAUDE.md, PLAN.md and Claude Code settings`
- [x] `feat(core): add config loader and attack taxonomy`
- [x] `feat(data): add CelebA-Spoof label reader and inventory script`
- [x] `feat(preprocess): add RetinaFace detector and square face crop`
- [x] `feat(scripts): add batched sharded face cropping`
- [x] `feat(data): build subject-disjoint CelebA-Spoof train/val manifest`
- [x] `feat(scripts): add manifest quality check with contact sheet`
- [x] `feat(eval): add PAD metrics and run logger`
- [x] `feat(m1): add LBP features and SVM pipeline`
- [x] `exp(m1): add LBP+SVM notebook`
- [x] `refactor: replace code comments with docstrings` (done inside each Stage 0 feature commit)
- [x] `test: add tests for metrics, manifests and square crop` (done inside each Stage 0 feature commit)
- [x] `data: add train/val manifest and inventory statistics` (after the check report is reviewed)

## Stage 1 — source-domain protocols P0/P1 (CelebA-Spoof test)

- [x] `feat(protocols): build P0/P1 manifests with shared bona fide`
- [x] `data: add P0/P1 crop manifests` (crop with the same pipeline, check report)
- [x] `exp(m1): run M1 on val, P0, P1 for seeds 0–2`

## Stage 2 — target-domain protocols P2/P3

- [x] `feat(data): add HQ-WMCA RGB reader`
- [x] `feat(data): add video frame sampler` (shared by video datasets)
- [x] `feat(crop): read video frames in the crop pipeline`
- [x] `feat(protocols): build HQ-WMCA test manifest` → `data: add P2/P3 HQ-WMCA manifests`
- [x] `feat(data): add Replay-Attack, OULU-NPU, MSU-MFSD readers` (one commit each)
- [x] CASIA-FASD and LCC-FASD dropped: only unofficial pre-cropped copies are available, without verifiable attack-type labels
- [x] `feat(data): add 3DMAD and CSMAD readers` (CSMAD: colour stream from .h5)
- [x] `data: add extra P2/P3 manifests and check reports`
- [x] `exp(m1): evaluate M1 on all protocols` (P3_csmad pending: rerun the eval notebook after CSMAD)

## Stage 3 — CNN models

- [x] `feat(train): add dataset, augmentations and training loop` (shared by M2/M3a/M3b)
- [x] `feat(m2): add MobileNetV2 classifier`
- [x] `exp(m2): add notebook and runs`
- [x] `feat(m3): add map head and binary-map target`
- [ ] `exp(m3a): runs` (training and validation done; evaluation pending)
- [x] `feat(depth): generate pseudo-depth with Depth Anything V2`
- [x] `exp(depth): validate pseudo-depth on 3DMAD`
- [ ] `exp(m3b): runs`

## Stage 4 — CLIP model

- [x] `feat(m4): add frozen CLIP ViT-B/16 feature cache`
- [x] `feat(m4): add CLIP-Adapter and linear probe (alpha = 0)`
- [x] `exp(m4): add notebook and runs`

## Stage 5 — analysis (allowed after the freeze)

- [x] `feat(analysis): compute effects Δ_A, Δ_D, Δ_AD` (spoofshift.evaluation)
- [x] `feat(analysis): add subject-level bootstrap CIs`
- [ ] `exp(analysis): add results tables and figures for chapter 3`
- [ ] tag `v1.0-freeze` (on request)
