# spoofshift — instructions for Claude Code

## Project

Master's thesis code (Ivan Franko National University of Lviv, defence December 2026):
face presentation attack detection under domain shift and attack-type shift.

Core design — a two-factor plan, one trained model evaluated with one frozen threshold:

|               | seen attack (A0: print, replay) | unseen attack (A1: 3D mask) |
|---------------|---------------------------------|-----------------------------|
| source domain | P0                              | P1                          |
| target domain | P2                              | P3                          |

Effects: attack = E(P1) − E(P0), domain = E(P2) − E(P0), interaction = E(P3) − E(P1) − E(P2) + E(P0),
where E is ACER. Interaction uncertainty: subject-level bootstrap.

Models: M1 LBP+SVM, M2 MobileNetV2 (binary head), M3a M2 + pixel-wise binary map, M3b M2 + pseudo-depth map
(Depth Anything V2), M4 CLIP ViT-B/16 + light adapter (alpha = 0 is a linear probe).
M2, M3a, M3b must differ only in the auxiliary target: same backbone, data, augmentations, epochs, seeds, loss form.

Datasets: CelebA-Spoof is the only training set (live + print + replay; paper masks excluded, 3D masks reserved
for P1). Everything else is test-only: HQ-WMCA-RGB (main target domain, P2 and P3), Replay-Attack, OULU-NPU,
MSU-MFSD (extra P2), 3DMAD, CSMAD (extra P3; 3DMAD also validates pseudo-depth). CASIA-FASD and LCC-FASD are not
used: only unofficial pre-cropped copies were available, without verifiable attack-type labels.

## Non-negotiable experimental rules

- Splits are subject-disjoint. Never mix datasets into one pool with a random split.
- Test-only datasets never enter training, validation or hyper-parameter selection.
- The threshold tau is the 0.99-quantile of validation bona fide scores (BPCER = 1 %), computed once per trained
  model on the CelebA-Spoof validation set and frozen for every protocol.
- APCER is reported per attack group; the headline APCER is the worst group (ISO/IEC 30107-3).
- Paired protocols share the bona fide set (P0/P1 and P2/P3); BPCER must be identical inside a pair.
- Every experiment runs for seeds 0, 1, 2 and appends one row per (model, seed, protocol) to `results/runs.csv`
  via `spoofshift.results.log_run`. Never edit or rewrite past rows.
- All face crops come from the same RetinaFace pipeline (`scripts/crop_faces.py`) for every dataset.
- Labels come from `spoofshift.taxonomy`; never hard-code dataset-specific attack names elsewhere.
- Experiment freeze: 1 November 2026. After that, only analysis and bug fixes.

## Data and licences

Dataset licences forbid redistribution. Never commit, upload or paste outside the machine: raw data, face crops,
depth maps, feature caches, model weights, contact sheets or any image of a face.
Never commit files with access tokens (`download_*.sh`, `configs/paths.local.yaml`, `.env`).
Committed: code, configs, manifests (file lists with labels), inventory statistics, `results/runs.csv`, figures
without faces.

## Repository layout

```
configs/      YAML configs; machine paths in configs/paths.local.yaml (git-ignored)
spoofshift/   library code: taxonomy, data readers, preprocessing, models, metrics, results
scripts/      command-line entry points (data preparation, cropping, checks)
notebooks/    experiment notebooks NN_<model>.ipynb; thin, they call the library
manifests/    CSV manifests; crop_path is relative to crops_root
tests/        pytest tests for library code
```

## Code style

- Python 3.10+, code, identifiers, docstrings, log messages and file output in English.
- No inline or block comments (`#`) in Python code. Explain intent in docstrings instead:
  every module, public class and public function has a docstring (Google style: summary line, then
  Args / Returns / Raises when non-trivial). Exceptions: `# noqa` and `# type:` pragmas.
  YAML configs may keep short comments next to parameters, they document the experiment.
- Type hints on all public functions. `from __future__ import annotations` at the top of modules.
- Small pure functions in `spoofshift/`; scripts and notebooks only orchestrate.
- No magic numbers in code: parameters live in `configs/*.yaml`.
- Paths through `spoofshift.config.load_paths()`; never hard-code absolute paths.
- Deterministic: seed numpy, torch and Python `random`; set `torch.backends.cudnn.benchmark = False` for runs
  that are reported.
- Format with `ruff format` and lint with `ruff check` before committing, if ruff is installed.

## Notebooks

- The research is carried out in the notebooks: each step is explained in a markdown cell, run in a short code
  cell and followed by its tables or plots. Models and other heavy code live in `spoofshift/` so the notebooks
  stay readable.
- One notebook per model or analysis, named `NN_<topic>.ipynb`. Reusable logic goes to `spoofshift/`, not cells.
- First cell: imports and config loading; last cells: logging to `results/runs.csv` and plots.
- Clear outputs before committing when they contain face images.

## Git workflow (single branch, approval-gated)

- All work happens on `dev`. `main` receives `dev` only at milestones, on the user's request. No feature or release
  branches.
- Work feature by feature following `PLAN.md`; never write several features at once.
- Every commit goes through the `commit-approval` skill: implement one feature, show the diff and the proposed
  message, stop, and commit only after the user's explicit approval; otherwise rework and show again.
- Milestones are marked with annotated tags (`v0.1-data`, `v1.0-freeze`), only when the user asks.

Commits:
- One logical change per commit (a function with its test, a config, a notebook section).
- Conventional Commits in English, imperative mood, subject ≤ 72 characters:
  `feat(data): add P0/P1 manifest builder`, `fix(crop): keep original image order`, `docs: describe manifests`,
  `refactor`, `test`, `chore`, `exp` (experiment results), `perf`.
- Body (optional) explains why, wrapped at 72 characters.
- Never add `Co-Authored-By`, "Generated with Claude Code" or any other AI attribution to commits, branches,
  tags or pull requests. The author is the repository owner only.
- Stage files explicitly (`git add <paths>`), never `git add -A` / `git add .`; check `git status` and
  `git diff --staged` before every commit so that no data, crops or secrets are included.
- Never amend, rebase, reset, tag, force-push or push to a remote without the user asking for it.

## Working method

- Take the next open item from `PLAN.md`; before writing code, state the plan in a few lines and ask if the
  design is ambiguous.
- Run every new script on a small sample first (`--limit`, `--benchmark`), then on full data.
- After a data step, run `scripts/check_manifest.py` and report the counts table.
- Add or update pytest tests for library functions you change; run `pytest -q` before committing.
- When a result looks too good or too bad, check for leakage (subject overlap, threshold computed on test,
  wrong label mapping) before reporting it.

## Communication

Reply to the user in Ukrainian. Keep code, commit messages and files in English.
