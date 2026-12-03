"""Assign exactly one failure label to every failed case (SPEC "Failure taxonomy").

Single-turn: mapped BFCL error_type (configs/failure_map.yaml) plus three refinements that the
error type alone cannot express (empty decode -> no_call; called name not in tools ->
hallucinated_function; cannot_find_match split by whether names match).

Multi-turn: rules over decoded calls vs ground truth, in the table's order, first match wins:
wrong_function, hallucinated_function, missing_required_arg, hallucinated_arg, wrong_arg_type,
wrong_arg_value, loop, premature_stop, state_mismatch; then the error_type fallback; else other.
"""

from __future__ import annotations

import ast
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from tle.config import REPORTS_DIR, load_config

ARG_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "float": (int, float), "number": (int, float),
    "boolean": (bool,), "array": (list, tuple), "tuple": (list, tuple), "dict": (dict,), "object": (dict,),
}


def norm_name(name: str) -> str:
    return name.replace(".", "_").lower()


# ---------- single-turn ----------

def _decoded(entry: dict[str, Any]) -> Any:
    d = entry.get("model_result_decoded")
    if isinstance(d, str):
        try:
            return ast.literal_eval(d)
        except (ValueError, SyntaxError):
            return None
    return d


def _looks_like_call_attempt(raw: Any) -> bool:
    if isinstance(raw, list):
        return len(raw) > 0
    if isinstance(raw, str):
        s = raw.strip()
        return "<tool_call>" in s or s.startswith("[") or s.startswith("{")
    return raw is not None


def _called_names(decoded: Any) -> list[str]:
    if not isinstance(decoded, list):
        return []
    names = []
    for item in decoded:
        if isinstance(item, dict) and len(item) == 1:
            names.append(next(iter(item)))
    return names


def _tool_names(prompt: Any) -> set[str]:
    fns = prompt.get("function", []) if isinstance(prompt, dict) else []
    return {norm_name(f["name"]) for f in fns if isinstance(f, dict) and "name" in f}


def _gt_names(possible_answer: Any) -> list[str]:
    if isinstance(possible_answer, list):
        return [next(iter(x)) for x in possible_answer if isinstance(x, dict) and len(x) == 1]
    return []


def label_single_turn(entry: dict[str, Any], category: str, fmap: dict[str, Any]) -> tuple[str, str]:
    et = entry.get("error_type") or ""
    if "irrelevance" in category:
        return fmap["single_turn"].get(et, "spurious_call"), et
    decoded = _decoded(entry)
    raw = entry.get("model_result_raw", entry.get("model_result"))
    if et.startswith("ast_decoder:"):
        return ("parse_error" if _looks_like_call_attempt(raw) else "no_call"), et
    if decoded == [] and category != "live_relevance":
        return "no_call", f"{et}|empty_decode"
    if et in ("simple_function_checker:wrong_func_name", "parallel_function_checker_no_order:cannot_find_match"):
        called = [norm_name(n) for n in _called_names(decoded)]
        tools = _tool_names(entry.get("prompt"))
        if tools and any(n not in tools for n in called):
            return "hallucinated_function", et
        gt = sorted(norm_name(n) for n in _gt_names(entry.get("possible_answer")))
        if sorted(called) != gt:
            return "wrong_function", et
        return "wrong_arg_value", et
    label = fmap["single_turn"].get(et)
    return (label, et) if label else ("other", f"unmapped:{et}")


# ---------- multi-turn ----------

def parse_call(s: str, schema_order: dict[str, list[str]]) -> tuple[str, dict[str, Any]] | None:
    """'cd(folder="x")' -> ("cd", {"folder": "x"}); positional args mapped by schema order."""
    try:
        node = ast.parse(s.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
    if name is None:
        return None
    args: dict[str, Any] = {}
    order = schema_order.get(name, [])
    try:
        for i, a in enumerate(node.args):
            args[order[i] if i < len(order) else f"__pos{i}"] = ast.literal_eval(a)
        for kw in node.keywords:
            if kw.arg is not None:
                args[kw.arg] = ast.literal_eval(kw.value)
    except (ValueError, SyntaxError):
        return None
    return name, args


def _canon(args: dict[str, Any]) -> str:
    return json.dumps(args, sort_keys=True, default=str)


def label_multi_turn(entry: dict[str, Any], tools: list[dict[str, Any]], fmap: dict[str, Any]) -> tuple[str, str]:
    err = entry.get("error") if isinstance(entry.get("error"), dict) else {}
    et = err.get("error_type") or entry.get("error_type") or ""
    fallback = fmap["multi_turn_fallback"]
    if et in ("multi_turn:inference_error", "multi_turn:force_terminated"):
        return fallback[et], et
    schemas = {t["name"]: t.get("parameters", {}) for t in tools}
    order = {n: list(s.get("properties", {})) for n, s in schemas.items()}
    decoded = entry.get("model_result_decoded")
    gt = entry.get("possible_answer")
    if not isinstance(decoded, list) or not isinstance(gt, list):
        label = fallback.get(et)
        return (label, et) if label else ("other", f"unmapped:{et}")

    model_turns: list[list[tuple[str, dict[str, Any]]]] = []
    for turn in decoded:
        calls = []
        for step in turn:
            for s in step if isinstance(step, list) else [step]:
                p = parse_call(s, order) if isinstance(s, str) else None
                if p:
                    calls.append(p)
        model_turns.append(calls)
    gt_turns = [[p for p in (parse_call(s, order) for s in turn) if p] for turn in gt]
    tool_names = set(schemas)

    checks: list[tuple[str, bool]] = []
    # wrong_function: in some turn a GT function is never called and an in-schema non-GT function is
    wrong_fn = False
    for m, g in zip(model_turns, gt_turns, strict=False):
        mn, gn = {c[0] for c in m}, {c[0] for c in g}
        if (gn - mn) and any(n in tool_names and n not in gn for n in mn):
            wrong_fn = True
    checks.append(("wrong_function", wrong_fn))
    checks.append(("hallucinated_function", any(c[0] not in tool_names for t in model_turns for c in t)))

    # Calls to a function the ground truth also calls in the same turn: argument rules apply.
    matched = [c for m, gts in zip(model_turns, gt_turns, strict=False) for c in m
               if c[0] in {x[0] for x in gts}]

    def any_call(pred: Any) -> bool:
        return any(pred(c) for c in matched)

    req = {n: set(s.get("required", [])) for n, s in schemas.items()}
    props = {n: s.get("properties", {}) for n, s in schemas.items()}
    checks.append(("missing_required_arg", any_call(lambda c: bool(req.get(c[0], set()) - set(c[1])))))
    checks.append(("hallucinated_arg", any_call(lambda c: any(k not in props.get(c[0], {}) for k in c[1]))))

    def bad_type(c: tuple[str, dict[str, Any]]) -> bool:
        for k, v in c[1].items():
            t = props.get(c[0], {}).get(k, {}).get("type")
            ok = ARG_TYPES.get(t)
            if ok and (not isinstance(v, ok) or (t in ("integer", "float", "number") and isinstance(v, bool))):
                return True
        return False
    checks.append(("wrong_arg_type", any_call(bad_type)))

    wrong_val = False
    for m, g in zip(model_turns, gt_turns, strict=False):
        m_by_name: dict[str, set[str]] = {}
        for name, args in m:
            m_by_name.setdefault(name, set()).add(_canon(args))
        for name, args in g:
            if name in m_by_name and _canon(args) not in m_by_name[name]:
                wrong_val = True
    checks.append(("wrong_arg_value", wrong_val))
    checks.append(("loop", any(max(Counter((n, _canon(a)) for n, a in t).values(), default=0) >= 3 for t in model_turns)))
    n_model, n_gt = sum(len(t) for t in model_turns), sum(len(t) for t in gt_turns)
    checks.append(("premature_stop", n_model < n_gt))
    checks.append(("state_mismatch", fallback.get(et) == "state_mismatch"))

    for label, hit in checks:
        if hit:
            return label, et
    label = fallback.get(et)
    return (label, et) if label else ("other", f"unmapped:{et}")


# ---------- driver ----------

def label_run(cases: pd.DataFrame, run_dir: Path, fmap: dict[str, Any] | None = None) -> pd.DataFrame:
    """Add `label` and `label_reason` columns for failed cases of one run."""
    from tle.analysis.parse_scores import load_scores

    fmap = fmap or load_config("failure_map")
    scores = load_scores(run_dir)
    tools_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    labels, reasons = [], []
    for row in cases.itertuples():
        if row.passed:
            labels.append(None)
            reasons.append(None)
            continue
        entry = scores[row.category]["failures"][row.id]
        if row.inference_error:
            labels.append("other")
            reasons.append("inference_error")
            continue
        if row.category.startswith("multi_turn"):
            if row.category not in tools_cache:
                from tle.bfcl import load_entries

                tools_cache[row.category] = {e["id"]: e.get("function", []) for e in load_entries(row.category)}
            lab, why = label_multi_turn(entry, tools_cache[row.category].get(row.id, []), fmap)
        else:
            lab, why = label_single_turn(entry, row.category, fmap)
        labels.append(lab)
        reasons.append(why)
    out = cases.copy()
    out["label"] = labels
    out["label_reason"] = reasons
    return out


def error_type_inventory(run_dirs: Iterable[tuple[str, Path]]) -> pd.DataFrame:
    """Every distinct error_type string per model label, from real score files."""
    from tle.analysis.parse_scores import error_type_of, load_scores

    rows = []
    for label, run_dir in run_dirs:
        for cat, sc in load_scores(run_dir).items():
            for e in sc["failures"].values():
                rows.append({"model": label, "category": cat, "error_type": error_type_of(e) or "<none>"})
    df = pd.DataFrame(rows, columns=["model", "category", "error_type"])
    return df.groupby(["error_type", "model"]).size().unstack(fill_value=0) if not df.empty else df


def write_error_type_report(inv: pd.DataFrame, path: Path | None = None) -> tuple[Path, list[str]]:
    fmap = load_config("failure_map")
    known = set(fmap["single_turn"]) | set(fmap["multi_turn_fallback"])
    path = path or REPORTS_DIR / "error_types.md"
    unmapped = [et for et in inv.index if et not in known] if not inv.empty else []
    lines = ["# BFCL error types seen in real runs", "",
             "Generated by `python -m tle failures dump-error-types`. Unmapped types need an entry in "
             "configs/failure_map.yaml.", ""]
    if inv.empty:
        lines.append("_No scored runs found._")
    else:
        cols = list(inv.columns)
        lines += ["| error_type | mapped | " + " | ".join(cols) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in cols) + " |"]
        for et, r in inv.iterrows():
            mapped = "yes" if et in known else "**NO**"
            lines.append(f"| `{et}` | {mapped} | " + " | ".join(str(int(r[c])) for c in cols) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, unmapped


def handcheck_sample(labeled: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """50 random labels across models, for a human to fill `human_label`."""
    failed = labeled[labeled["label"].notna()].sort_values(["model", "id"])
    rng = random.Random(seed)
    idx = rng.sample(range(len(failed)), min(n, len(failed)))
    out = failed.iloc[sorted(idx)][["model", "run_id", "category", "id", "label", "label_reason"]].copy()
    out["human_label"] = ""
    return out
