"""Repo paths and YAML config loading."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml


def _find_repo_root() -> Path:
    env = os.environ.get("TLE_REPO_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").is_dir():
            return parent
    return Path.cwd().resolve()


REPO_ROOT: Path = _find_repo_root()
CONFIG_DIR: Path = REPO_ROOT / "configs"
RUNS_DIR: Path = REPO_ROOT / "runs"
REPORTS_DIR: Path = REPO_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"


@cache
def load_config(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml. Cached; treat the result as read-only."""
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def repo_path(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def model_cfg(key: str) -> dict[str, Any]:
    models = load_config("models")
    if key not in models or key == "headroom_fallback":
        raise KeyError(f"Unknown model key '{key}'. Known: {[k for k in models if k != 'headroom_fallback']}")
    return dict(models[key])


def required_categories() -> dict[str, int]:
    return dict(load_config("eval")["required_categories"])


def all_eval_categories(include_optional: bool | None = None) -> dict[str, int]:
    cfg = load_config("eval")
    cats = dict(cfg["required_categories"])
    if include_optional is None:
        include_optional = bool(cfg.get("run_optional", False))
    if include_optional:
        cats.update(cfg.get("optional_categories", {}))
    return cats


def load_dotenv_if_present() -> None:
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
