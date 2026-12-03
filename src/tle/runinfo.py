"""Run ids, run.json snapshots and environment capture."""

from __future__ import annotations

import datetime as dt
import json
import logging
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from tle.config import CONFIG_DIR, REPO_ROOT, RUNS_DIR

log = logging.getLogger(__name__)

TRACKED_PACKAGES = [
    "bfcl-eval", "vllm", "torch", "transformers", "unsloth", "unsloth_zoo", "trl", "peft",
    "bitsandbytes", "datasets", "accelerate", "openai", "datasketch", "rapidfuzz", "pandas",
    "numpy", "matplotlib",
]


def git_sha7() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO_ROOT, capture_output=True,
            text=True, check=True,
        )
        return out.stdout.strip() or "nogit00"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit00"


def git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        )
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def make_run_id(model_key: str, suffix: str | None = None, date: dt.date | None = None) -> str:
    """<YYYYMMDD>_<model_key>_<git sha7>[_<suffix>].

    The suffix (e.g. `dev`, `mt2`, `train`) keeps same-day runs of one model apart; see DECISIONS.md.
    """
    d = (date or dt.date.today()).strftime("%Y%m%d")
    rid = f"{d}_{model_key}_{git_sha7()}"
    if suffix:
        rid += f"_{suffix}"
    return rid


def unique_run_dir(run_id: str) -> tuple[str, Path]:
    """Never overwrite a run: append -2, -3 ... if the folder already exists."""
    candidate, n = run_id, 1
    while (RUNS_DIR / candidate).exists():
        n += 1
        candidate = f"{run_id}-{n}"
    path = RUNS_DIR / candidate
    path.mkdir(parents=True)
    return candidate, path


def package_versions(names: list[str] | None = None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names or TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def gpu_info() -> dict[str, Any]:
    """Name / driver / CUDA from nvidia-smi; empty when there is no GPU."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    cuda = None
    for line in full.splitlines():
        if "CUDA Version" in line:
            cuda = line.split("CUDA Version:")[-1].strip(" |")
    gpus = [dict(zip(["name", "driver", "memory"], [x.strip() for x in row.split(",")], strict=False)) for row in q]
    return {"gpus": gpus, "name": gpus[0]["name"] if gpus else None, "count": len(gpus), "cuda_driver_api": cuda}


def config_snapshot() -> dict[str, Any]:
    import yaml

    snap = {}
    for p in sorted(CONFIG_DIR.glob("*.yaml")):
        snap[p.stem] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return snap


def base_run_record(run_id: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "kind": kind,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha7(),
        "git_dirty": git_dirty(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "gpu": gpu_info(),
        "config": config_snapshot(),
        **extra,
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def update_run_json(run_dir: Path, **fields: Any) -> dict[str, Any]:
    path = run_dir / "run.json"
    rec = read_json(path) if path.exists() else {}
    rec.update(fields)
    write_json(path, rec)
    return rec


def iter_runs() -> list[tuple[Path, dict[str, Any]]]:
    out = []
    if not RUNS_DIR.exists():
        return out
    for d in sorted(RUNS_DIR.iterdir()):
        rj = d / "run.json"
        if d.is_dir() and rj.exists():
            out.append((d, read_json(rj)))
    return out
