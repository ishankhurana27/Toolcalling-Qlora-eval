"""Thin, verified access to the installed bfcl_eval package.

bfcl_eval reads BFCL_PROJECT_ROOT at import time (and creates result/, score/ and
.file_locks/ there), so every import of bfcl_eval in this repo goes through `bfcl()`,
which sets the variable to the repo root first.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from tle.config import REPO_ROOT, load_config, load_dotenv_if_present


def ensure_bfcl_env() -> dict[str, str]:
    load_dotenv_if_present()
    if not os.environ.get("BFCL_PROJECT_ROOT"):
        os.environ["BFCL_PROJECT_ROOT"] = str(REPO_ROOT)
    # BFCL prints emoji through tqdm; Windows consoles default to cp1252.
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    return {"BFCL_PROJECT_ROOT": os.environ["BFCL_PROJECT_ROOT"]}


@lru_cache(maxsize=1)
def bfcl() -> ModuleType:
    ensure_bfcl_env()
    import bfcl_eval

    from tle.bfcl_plugin import register

    register()
    return bfcl_eval


def bfcl_version() -> str:
    from importlib.metadata import version

    return version("bfcl-eval")


def assert_bfcl_version() -> None:
    want = str(load_config("eval")["bfcl_eval_version"])
    have = bfcl_version()
    if have != want:
        raise RuntimeError(f"bfcl-eval=={have} installed but configs/eval.yaml pins {want}")


def bfcl_cli() -> list[str]:
    """The BFCL CLI, run through the current interpreter so the same venv is used.

    `tle.bfcl_entry` is BFCL's own CLI plus this project's extra model keys (tle.bfcl_plugin).
    """
    return [sys.executable, "-m", "tle.bfcl_entry"]


def bfcl_data_dir() -> Path:
    return Path(bfcl().__file__).parent / "data"


def load_entries(category: str) -> list[dict[str, Any]]:
    """Test entries exactly as BFCL's generator sees them (with language hints, predefined functions)."""
    bfcl()
    from bfcl_eval.utils import load_dataset_entry

    return load_dataset_entry(category)


def load_possible_answers(category: str) -> dict[str, Any]:
    """id -> ground_truth, from the installed package."""
    import json

    path = bfcl_data_dir() / "possible_answer" / f"BFCL_v4_{category}.json"
    if not path.exists():
        return {}
    out: dict[str, Any] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row["ground_truth"]
    return out


def supported_model_keys() -> set[str]:
    bfcl()
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    return set(MODEL_CONFIG_MAPPING)


def model_config(bfcl_key: str) -> Any:
    bfcl()
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    return MODEL_CONFIG_MAPPING[bfcl_key]


def default_temperature() -> float:
    """The temperature `bfcl generate` uses when the flag is not passed (we never pass it)."""
    bfcl()
    import inspect

    from bfcl_eval.__main__ import generate

    default = inspect.signature(generate).parameters["temperature"].default
    return float(getattr(default, "default", default))


def build_handler(bfcl_key: str, temperature: float | None = None) -> Any:
    cfg = model_config(bfcl_key)
    temp = default_temperature() if temperature is None else temperature
    return cfg.model_handler(
        model_name=cfg.model_name,
        temperature=temp,
        registry_name=bfcl_key,
        is_fc_model=cfg.is_fc_model,
    )
