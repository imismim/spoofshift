---
name: commit-approval
description: Implement spoofshift work one feature at a time and commit only after the user explicitly approves the change. Use for every code, config or notebook change and whenever the user says "commit", "закоміть", "наступна фіча" or "next feature".
---

# Approval-gated feature commits

All work happens on one branch, `dev`. If `git branch --show-current` is not `dev`, say so and ask before doing anything. There are no feature branches.
A feature is one small, reviewable unit: one function or module with its test, one script, one config, or one notebook section.
Never write several features at once.

## 1. Plan the feature

1. Run `git status`. If the working tree has uncommitted changes that are not part of this feature, list them and ask what to do.
2. Take the next open item from `PLAN.md` (or the item the user names).
3. In Ukrainian, describe in 3–6 lines:
   - what will be added or changed;
   - which files will be touched;
   - how it will be checked.
4. If the design is ambiguous, ask. If it is clear, continue.

## 2. Implement

1. Write only this feature's code. Follow the code style in CLAUDE.md: no `#` comments, Google-style docstrings, type hints, parameters in YAML.
2. Run the checks that exist:
   - `ruff format <files>` and `ruff check <files>`;
   - `pytest -q`;
   - a smoke run on a small sample (`--limit`, `--benchmark`) for scripts.

## 3. Present for review, then STOP

Show the user, in this order:

1. **What was done.** Two or three lines in Ukrainian.
2. **Files.** `git status --short` limited to this feature's paths, and `git diff --stat`.
3. **Key diff.** The important hunks, or the full diff when it is short (under ~150 lines).
4. **Checks.** Their result: passed, failed, or which ones were skipped and why.
5. **Proposed commit message.** Conventional Commit in English, for example:
   ```
   feat(protocols): build P0/P1 manifests from CelebA-Spoof test
   ```
   If the feature is too large for one commit, propose a split: a list of commits, each with its files.
6. **The question** «Комітити? (так / ні + що переробити)».

Then end the turn. Do not stage, commit or start the next feature until the user replies.

## 4. Act on the reply

- **Approval** ("так", "ок", "approve", "комміть", "+"):
  1. Stage the listed paths explicitly: `git add <path> <path>`. Never use `git add -A`, `git add .` or `git commit -a`.
  2. Run `git diff --staged --stat`. Confirm it contains only the presented files, and no data, crops, weights, caches, tokens or face images.
  3. Commit with exactly the approved message. Add no `Co-Authored-By` and no other AI attribution.
  4. Reply with one line: `<short hash> <subject>`.
  5. Tick the item in `PLAN.md`. The tick goes into the same commit when PLAN.md was among the presented files; otherwise mention it for the next commit.
  6. Propose the next feature (step 1). Do not start it without a go-ahead.
- **Rework requested** ("ні", or any remarks):
  1. Apply the remarks.
  2. Re-run the checks.
  3. Present again from step 3, showing only what changed since the last review.
  4. Repeat until approved.
- **Changed message only:** commit with the user's wording.
- **Discard** ("відкинь", "скасуй"): ask before running anything destructive (`git restore`, `git checkout --`, deleting files). Then revert only this feature's files.

## Hard rules

- No commit without an explicit approval given in the current exchange. Earlier approvals do not carry over to new changes.
- Never amend, rebase, reset, push, tag or force anything unless the user asks for that specific command.
- Never read, stage or print `download_*.sh`, `configs/paths.local.yaml` or `.env`.
- Notebooks: clear outputs that contain face images before presenting them.
