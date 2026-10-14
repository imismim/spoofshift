"""Tests for spoofshift.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from spoofshift import config


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point REPO_ROOT at a temporary repository with a default paths.yaml."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yaml").write_text(
        "crops_root: crops\nreports_root: reports\n"
    )
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("SPOOFSHIFT_CROPS_ROOT", raising=False)
    monkeypatch.delenv("SPOOFSHIFT_REPORTS_ROOT", raising=False)
    return tmp_path


def test_load_yaml_empty_file_returns_empty_dict(tmp_path: Path) -> None:
    """An empty YAML file is read as an empty mapping."""
    f = tmp_path / "empty.yaml"
    f.write_text("")
    assert config.load_yaml(f) == {}


def test_resolve_path_relative_to_repo_root(fake_repo: Path) -> None:
    """Relative paths are anchored at the repository root."""
    assert config.resolve_path("crops") == (fake_repo / "crops").resolve()


def test_resolve_path_keeps_absolute(tmp_path: Path) -> None:
    """Absolute paths are returned unchanged."""
    assert config.resolve_path(tmp_path / "x") == tmp_path / "x"


def test_resolve_path_expands_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Environment variables inside the path are expanded."""
    monkeypatch.setenv("SPOOFSHIFT_TEST_DIR", str(tmp_path))
    assert config.resolve_path("$SPOOFSHIFT_TEST_DIR/x") == tmp_path / "x"


def test_load_paths_defaults(fake_repo: Path) -> None:
    """Without overrides every key resolves against the repository root."""
    paths = config.load_paths()
    assert paths == {
        "crops_root": fake_repo / "crops",
        "reports_root": fake_repo / "reports",
    }


def test_load_paths_local_overrides_defaults(
    fake_repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keys in paths.local.yaml replace the defaults, other keys are kept."""
    other = tmp_path_factory.mktemp("crops")
    (fake_repo / "configs" / "paths.local.yaml").write_text(f"crops_root: {other}\n")
    paths = config.load_paths()
    assert paths["crops_root"] == other
    assert paths["reports_root"] == fake_repo / "reports"


def test_load_paths_env_overrides_local(
    fake_repo: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPOOFSHIFT_<KEY> takes precedence over paths.local.yaml."""
    local = tmp_path_factory.mktemp("local")
    env = tmp_path_factory.mktemp("env")
    (fake_repo / "configs" / "paths.local.yaml").write_text(f"crops_root: {local}\n")
    monkeypatch.setenv("SPOOFSHIFT_CROPS_ROOT", str(env))
    assert config.load_paths()["crops_root"] == env
