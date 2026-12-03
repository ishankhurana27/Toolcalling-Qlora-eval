"""Aggregate accuracy, bootstrap CIs, McNemar, function/argument accuracy, steps per task.

BFCL's own `Overall Acc` is never used: it counts unevaluated categories as 0.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

ARG_LABELS = {"missing_required_arg", "hallucinated_arg", "wrong_arg_type", "wrong_arg_value"}


def bootstrap_ci(passed: np.ndarray, n_resamples: int = 1000, seed: int = 42, ci: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap over cases."""
    x = np.asarray(passed, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A pass, B fail) and c (A fail, B pass)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def aggregate(df: pd.DataFrame, categories: list[str], *, n_resamples: int = 1000, seed: int = 42,
              ci: float = 0.95) -> dict[str, Any]:
    """Case-weighted accuracy over `categories` with a bootstrap CI."""
    sub = df[df["category"].isin(categories)]
    missing = sorted(set(categories) - set(sub["category"]))
    if sub.empty:
        return {"acc": None, "n": 0, "ci": (None, None), "missing": missing}
    lo, hi = bootstrap_ci(sub["passed"].to_numpy(), n_resamples, seed, ci)
    return {"acc": float(sub["passed"].mean()), "n": int(len(sub)), "ci": (lo, hi), "missing": missing}


def paired(df_a: pd.DataFrame, df_b: pd.DataFrame, categories: list[str]) -> dict[str, Any]:
    """McNemar on paired per-case pass/fail. a = reference (base), b = candidate (tuned)."""
    a = df_a[df_a["category"].isin(categories)][["id", "passed"]]
    b = df_b[df_b["category"].isin(categories)][["id", "passed"]]
    m = a.merge(b, on="id", suffixes=("_a", "_b"))
    if m.empty:
        return {"n_pairs": 0, "fixed": 0, "regressed": 0, "delta": None, "p": None}
    fixed = int((~m["passed_a"] & m["passed_b"]).sum())
    regressed = int((m["passed_a"] & ~m["passed_b"]).sum())
    return {
        "n_pairs": int(len(m)),
        "fixed": fixed,
        "regressed": regressed,
        "delta": float(m["passed_b"].mean() - m["passed_a"].mean()),
        "p": mcnemar_exact(regressed, fixed),
    }


def function_and_argument_accuracy(df: pd.DataFrame, call_categories: list[str]) -> dict[str, Any]:
    """Function selection: passed or failed only on arguments. Argument: passed / function-correct.

    Requires a `label` column on failed rows (from failures.py).
    """
    sub = df[df["category"].isin(call_categories)]
    if sub.empty:
        return {"function_selection": None, "argument": None, "n": 0}
    fn_ok = sub["passed"] | sub["label"].isin(ARG_LABELS)
    n_fn_ok = int(fn_ok.sum())
    return {
        "function_selection": float(fn_ok.mean()),
        "argument": float(sub["passed"].sum() / n_fn_ok) if n_fn_ok else None,
        "n": int(len(sub)),
        "n_function_correct": n_fn_ok,
    }


def steps_per_task(df: pd.DataFrame, category: str = "multi_turn_base") -> dict[str, Any]:
    sub = df[(df["category"] == category) & df["n_steps"].notna()]
    if sub.empty:
        return {}

    def stats(s: pd.DataFrame) -> dict[str, Any]:
        if s.empty:
            return {"n": 0, "mean_steps": None, "ratio_to_gt": None}
        ratio = (s["n_steps"] / s["n_gt_calls"]).replace([np.inf], np.nan) if "n_gt_calls" in s else None
        return {
            "n": int(len(s)),
            "mean_steps": float(s["n_steps"].mean()),
            "mean_gt_calls": float(s["n_gt_calls"].mean()) if s["n_gt_calls"].notna().any() else None,
            "ratio_to_gt": float(ratio.mean()) if ratio is not None and ratio.notna().any() else None,
        }

    return {"all": stats(sub), "passed": stats(sub[sub["passed"]]), "failed": stats(sub[~sub["passed"]])}
