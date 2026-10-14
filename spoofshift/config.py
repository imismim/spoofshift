"""Configuration helpers: YAML loading and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed mapping; an empty dict when the file is empty.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path: str | Path) -> Path:
    """Expand ``~`` and environment variables and make the path absolute.

    Args:
        path: Absolute path, or a path relative to the repository root.

    Returns:
        The absolute path; relative paths are resolved against ``REPO_ROOT``.
    """
    p = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_paths() -> dict[str, Path]:
    """Load machine paths from ``configs/paths.yaml`` with local overrides.

    Keys in ``configs/paths.local.yaml`` (git-ignored) override the defaults, and an
    environment variable ``SPOOFSHIFT_<KEY_IN_UPPERCASE>`` (e.g. ``SPOOFSHIFT_CROPS_ROOT``)
    overrides both.

    Returns:
        A mapping from path key to an absolute path.
    """
    cfg = load_yaml(REPO_ROOT / "configs" / "paths.yaml")
    local = REPO_ROOT / "configs" / "paths.local.yaml"
    if local.exists():
        cfg.update(load_yaml(local))
    out = {}
    for key, value in cfg.items():
        env = os.environ.get(f"SPOOFSHIFT_{key.upper()}")
        out[key] = resolve_path(env if env else value)
    return out
