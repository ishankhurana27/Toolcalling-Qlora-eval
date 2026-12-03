"""Dev subset: 15% of each category, at least 10 cases, seed 42 (SPEC "Evaluation protocol").

Written in BFCL's own id-file format to $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json,
which `bfcl generate --run-ids` reads. Only used for smoke tests and follow-up-run screening.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from tle.config import all_eval_categories, load_config, repo_path


def _id_sort_key(case_id: str) -> tuple[str, int]:
    prefix, _, num = case_id.rpartition("_")
    return (prefix, int(num)) if num.isdigit() else (case_id, -1)


def sample_ids(ids: list[str], fraction: float, minimum: int, seed: int) -> list[str]:
    n = min(len(ids), max(minimum, math.ceil(fraction * len(ids))))
    ordered = sorted(ids, key=_id_sort_key)
    picked = random.Random(seed).sample(ordered, n)
    return sorted(picked, key=_id_sort_key)


def build_dev_subset(categories: dict[str, int] | None = None) -> dict[str, list[str]]:
    from tle.bfcl import load_entries

    cfg = load_config("eval")["dev_subset"]
    cats = categories or all_eval_categories()
    out: dict[str, list[str]] = {}
    for cat in cats:
        ids = [e["id"] for e in load_entries(cat)]
        out[cat] = sample_ids(ids, float(cfg["fraction"]), int(cfg["min_per_category"]), int(cfg["seed"]))
    return out


def dev_subset_path() -> Path:
    return repo_path(load_config("eval")["dev_subset"]["file"])


def write_dev_subset(subset: dict[str, list[str]], path: Path | None = None) -> Path:
    path = path or dev_subset_path()
    path.write_text(json.dumps(subset, indent=2) + "\n", encoding="utf-8")
    return path


def read_dev_subset(path: Path | None = None) -> dict[str, list[str]]:
    return json.loads((path or dev_subset_path()).read_text(encoding="utf-8"))
