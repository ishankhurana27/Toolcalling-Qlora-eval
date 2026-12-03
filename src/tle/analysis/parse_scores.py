"""Read BFCL result/ and score/ files of one run into a per-case table.

Formats (verified against bfcl-eval 2026.3.23):
  result/<model_dir>/<group>/BFCL_v4_<cat>_result.json  JSONL, one entry per case:
      {id, result, input_token_count, output_token_count, latency, [inference_log], ...}
      multi-turn: result is list[turn][step]; token counts and latency are nested lists.
      failed inference: result == "Error during inference: ..." (scored as a failure).
  score/<model_dir>/<group>/BFCL_v4_<cat>_score.json    JSONL: header line
      {accuracy, correct_count, total_count}, then one entry per FAILED case with
      error_type at top level (single-turn) or under error.error_type (multi-turn).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

_FILE = re.compile(r"^BFCL_v4_(?P<cat>.+)_(?P<kind>result|score)\.json$")
INFERENCE_ERROR_PREFIX = "Error during inference"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _files(root: Path, kind: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not root.exists():
        return out
    for p in root.rglob(f"BFCL_v4_*_{kind}.json"):
        m = _FILE.match(p.name)
        if m and m.group("kind") == kind:
            out[m.group("cat")] = p
    return out


def _flat_sum(x: Any) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, list):
        return sum(_flat_sum(v) for v in x)
    return 0.0


def error_type_of(entry: dict[str, Any]) -> str | None:
    if entry.get("error_type"):
        return entry["error_type"]
    err = entry.get("error")
    if isinstance(err, dict):
        return err.get("error_type")
    return None


def n_steps(result: Any) -> int | None:
    """Model calls in a multi-turn case: number of step responses across turns."""
    if isinstance(result, list) and all(isinstance(t, list) for t in result):
        return sum(len(t) for t in result)
    return None


def load_scores(run_dir: Path) -> dict[str, dict[str, Any]]:
    """category -> {"header": {...}, "failures": {id: entry}}"""
    out = {}
    for cat, path in _files(run_dir / "score", "score").items():
        rows = read_jsonl(path)
        header, fails = rows[0], rows[1:]
        out[cat] = {"header": header, "failures": {r["id"]: r for r in fails if "id" in r}, "path": str(path)}
    return out


def load_results(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {cat: read_jsonl(p) for cat, p in _files(run_dir / "result", "result").items()}


def load_run_cases(run_dir: Path, gt_calls: dict[str, int] | None = None) -> pd.DataFrame:
    """One row per evaluated case: id, category, passed, error_type, tokens, latency, steps."""
    scores = load_scores(run_dir)
    results = load_results(run_dir)
    rows = []
    for cat, entries in results.items():
        sc = scores.get(cat)
        if sc is None:
            continue  # generated but not evaluated
        fails = sc["failures"]
        for e in entries:
            res = e.get("result")
            fail = fails.get(e["id"])
            rows.append({
                "id": e["id"],
                "category": cat,
                "passed": fail is None,
                "error_type": error_type_of(fail) if fail else None,
                "inference_error": isinstance(res, str) and res.startswith(INFERENCE_ERROR_PREFIX),
                "input_tokens": _flat_sum(e.get("input_token_count", 0)),
                "output_tokens": _flat_sum(e.get("output_token_count", 0)),
                "latency_s": _flat_sum(e.get("latency", 0)),
                "n_steps": n_steps(res) if cat.startswith("multi_turn") else None,
                "n_gt_calls": (gt_calls or {}).get(e["id"]),
            })
        # BFCL's own header must agree with what we derived.
        n_cat = sum(1 for r in rows if r["category"] == cat)
        h = sc["header"]
        if h.get("total_count") != n_cat or h.get("correct_count") != n_cat - len(fails):
            raise ValueError(
                f"{run_dir.name}/{cat}: score header {h} disagrees with {n_cat} results / {len(fails)} failures"
            )
    cols = ["id", "category", "passed", "error_type", "inference_error", "input_tokens",
            "output_tokens", "latency_s", "n_steps", "n_gt_calls"]
    return pd.DataFrame(rows, columns=cols)


def gt_call_counts(categories: list[str]) -> dict[str, int]:
    """Ground-truth call count per multi-turn case, from the installed package."""
    from tle.bfcl import load_possible_answers

    out: dict[str, int] = {}
    for cat in categories:
        if not cat.startswith("multi_turn"):
            continue
        for cid, gt in load_possible_answers(cat).items():
            out[cid] = sum(len(turn) for turn in gt)
    return out
