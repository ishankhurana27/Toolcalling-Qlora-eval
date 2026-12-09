"""`make analyze`: committed runs/ -> metrics, costs, failure labels.

Outputs (all regenerated, never hand-edited):
  runs/<run_id>/metrics.json   per-run accuracy per category + failure label counts
  reports/analysis.json        everything the report needs
  reports/cases.csv            one row per (model, case) with pass/fail and failure label
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd

from tle.analysis import cost as C
from tle.analysis.failures import label_run
from tle.analysis.metrics import aggregate, function_and_argument_accuracy, paired, steps_per_task
from tle.analysis.parse_scores import gt_call_counts, load_run_cases
from tle.config import REPORTS_DIR, all_eval_categories, load_config
from tle.runinfo import iter_runs, write_json

log = logging.getLogger(__name__)

MODEL_ORDER = ["base", "tuned", "api", "ref"]


def _order_key(label: str) -> tuple[int, str]:
    root = label.split("_")[0]
    return (MODEL_ORDER.index(root) if root in MODEL_ORDER else len(MODEL_ORDER), label)


def select_runs() -> dict[str, Any]:
    """Latest completed full run per (model label, category); repeats kept separately."""
    pins = load_config("eval").get("report", {}).get("pins", {}) or {}
    runs = [(d, r) for d, r in iter_runs() if r.get("kind") == "full" and r.get("status") == "done"]
    runs.sort(key=lambda x: x[1].get("created_utc", ""))
    primary: dict[str, dict[str, tuple[Path, dict]]] = {}
    repeats: dict[str, list[tuple[Path, dict]]] = {}
    for d, r in runs:
        label = r.get("model_label", r["model_key"])
        if label in pins and r["run_id"] not in pins[label]:
            continue
        if int(r.get("repeat", 1)) > 1:
            repeats.setdefault(label, []).append((d, r))
            continue
        for cat in r.get("categories", []):
            primary.setdefault(label, {})[cat] = (d, r)  # later runs override earlier
    return {"primary": primary, "repeats": repeats}


def latest_latency() -> dict[str, dict[str, Any]]:
    out = {}
    for _d, r in iter_runs():
        if r.get("kind") == "latency" and r.get("status") == "done":
            out[r.get("model_label", r["model_key"])] = {"run_id": r["run_id"], **r.get("latency_summary", {})}
    return out


def latest_train_run() -> dict[str, Any] | None:
    trains = [r for _, r in iter_runs() if r.get("kind") == "train" and r.get("status") == "done"]
    trains.sort(key=lambda r: r.get("created_utc", ""))
    return trains[-1] if trains else None


def _clean(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def analyze() -> dict[str, Any]:
    ecfg = load_config("eval")
    models_cfg = load_config("models")
    pricing = load_config("pricing")
    stat = ecfg["statistics"]
    groups = ecfg["groups"]
    cats = list(all_eval_categories())
    gt = gt_call_counts(cats + list(ecfg.get("optional_categories", {})))
    sel = select_runs()

    frames = []
    run_meta: dict[str, dict[str, Any]] = {}
    per_model_runs: dict[str, list[dict[str, Any]]] = {}
    loaded: dict[str, pd.DataFrame] = {}
    for label, by_cat in sel["primary"].items():
        for cat, (d, r) in by_cat.items():
            if r["run_id"] not in loaded:
                cases = load_run_cases(d, gt)
                loaded[r["run_id"]] = label_run(cases, d)
                run_meta[r["run_id"]] = r
                _write_run_metrics(d, loaded[r["run_id"]])
            df = loaded[r["run_id"]]
            sub = df[df["category"] == cat].copy()
            sub["model"], sub["run_id"] = label, r["run_id"]
            frames.append(sub)
        per_model_runs[label] = sorted({r["run_id"] for _, r in by_cat.values()})
    cases = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["model", "run_id", "id", "category", "passed", "label"])

    models = sorted(cases["model"].unique(), key=_order_key) if not cases.empty else []
    out: dict[str, Any] = {"models": {}, "paired": {}, "repeats": {}, "warnings": [],
                           "bfcl_eval_version": ecfg["bfcl_eval_version"]}

    lat = latest_latency()
    report_labels = load_config("eval").get("report", {}).get("labels", {}) or {}
    for m in models:
        df = cases[cases["model"] == m]
        key = m.split("_")[0] if m.split("_")[0] in models_cfg else m
        # Follow-up labels (e.g. tuned_v2) share their root's config; eval.yaml report.labels
        # gives them their own display label and color.
        mc = {**models_cfg.get(key, {}), **report_labels.get(m, {})}
        per_cat = {}
        for cat in cats:
            a = aggregate(df, [cat], n_resamples=stat["bootstrap_resamples"], seed=stat["seed"], ci=stat["ci"])
            if a["n"]:
                per_cat[cat] = a
        aggs = {g: aggregate(df, cs, n_resamples=stat["bootstrap_resamples"], seed=stat["seed"], ci=stat["ci"])
                for g, cs in groups.items()}
        failed = df[~df["passed"]]
        label_counts = failed["label"].value_counts().to_dict()
        other_share = label_counts.get("other", 0) / len(failed) if len(failed) else 0.0
        if other_share > load_config("failure_map")["other_max_share"]:
            out["warnings"].append(f"{m}: 'other' is {other_share:.1%} of failures (> 5%); extend configs/failure_map.yaml")
        cost = _model_cost(m, mc, df, per_model_runs[m], run_meta, pricing, out["warnings"])
        out["models"][m] = {
            "label": mc.get("label", m),
            "color": mc.get("color"),
            "kind": mc.get("kind"),
            "bfcl_key": mc.get("bfcl_key"),
            "runs": per_model_runs[m],
            "per_category": per_cat,
            "aggregates": aggs,
            "fn_arg": function_and_argument_accuracy(df, groups["single_turn_call"]),
            "steps": steps_per_task(df),
            "failures": {"n": int(len(failed)), "labels": label_counts, "other_share": other_share},
            "inference_errors": int(df["inference_error"].sum()),
            "cost": cost,
            "latency": lat.get(m),
        }

    # tuned (and follow-ups) vs base
    if "base" in models:
        base = cases[cases["model"] == "base"]
        for m in models:
            if not m.startswith("tuned"):
                continue
            cand = cases[cases["model"] == m]
            out["paired"][m] = {
                "per_category": {c: paired(base, cand, [c]) for c in cats},
                "aggregates": {g: paired(base, cand, cs) for g, cs in groups.items()},
            }

    # multi_turn_base repeats (variance)
    for label, reps in sel["repeats"].items():
        vals = []
        for d, r in reps:
            df = load_run_cases(d, gt)
            sub = df[df["category"] == "multi_turn_base"]
            if len(sub):
                vals.append({"run_id": r["run_id"], "repeat": r.get("repeat"), "acc": float(sub["passed"].mean()), "n": int(len(sub))})
        primary = out["models"].get(label, {}).get("per_category", {}).get("multi_turn_base")
        out["repeats"][label] = {"primary": primary["acc"] if primary else None, "repeats": vals}

    # headline
    out["headline"] = _headline(out, cases)
    out["training"] = _training_summary(pricing, out["warnings"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(REPORTS_DIR / "analysis.json", _clean(out))
    cases.sort_values(["model", "category", "id"]).to_csv(REPORTS_DIR / "cases.csv", index=False)
    for w in out["warnings"]:
        log.warning(w)
    return out


def _write_run_metrics(run_dir: Path, df: pd.DataFrame) -> None:
    per_cat = {c: {"acc": float(g["passed"].mean()), "n": int(len(g)), "correct": int(g["passed"].sum())}
               for c, g in df.groupby("category")}
    labels = df[~df["passed"]]["label"].value_counts().to_dict()
    write_json(run_dir / "metrics.json", {"per_category": per_cat, "failure_labels": labels,
                                          "inference_errors": int(df["inference_error"].sum()),
                                          "input_tokens": float(df["input_tokens"].sum()),
                                          "output_tokens": float(df["output_tokens"].sum())})


def _model_cost(m: str, mc: dict[str, Any], df: pd.DataFrame, run_ids: list[str],
                meta: dict[str, dict[str, Any]], pricing: dict[str, Any], warnings: list[str]) -> dict[str, Any] | None:
    try:
        if mc.get("kind") == "api":
            return C.api_cost(df, C.api_price(pricing, mc["bfcl_key"]))
        runs = [{"wall_time_s": meta[r]["wall_time_s"], "n_cases": meta[r]["n_cases"],
                 "gpu_name": (meta[r].get("gpu") or {}).get("name"),
                 "gpu_count": (meta[r].get("gpu") or {}).get("count")} for r in run_ids]
        return C.local_cost(runs, pricing)
    except (C.MissingPrice, KeyError) as e:
        warnings.append(f"{m}: cost not computed: {e}")
        return None


def _training_summary(pricing: dict[str, Any], warnings: list[str]) -> dict[str, Any] | None:
    tr = latest_train_run()
    if not tr:
        return None
    out = {"run_id": tr["run_id"], "wall_time_s": tr.get("wall_time_s"), "gpu": (tr.get("gpu") or {}).get("name")}
    try:
        out["cost"] = C.training_cost(tr, pricing)
    except (C.MissingPrice, KeyError) as e:
        warnings.append(f"training cost not computed: {e}")
    return out


def _headline(out: dict[str, Any], cases: pd.DataFrame) -> dict[str, Any]:
    ms = out["models"]
    h: dict[str, Any] = {"complete": False}
    if "tuned" not in ms or "api" not in ms:
        return h
    t, a = ms["tuned"], ms["api"]
    st_t, st_a = t["aggregates"]["single_turn_call"]["acc"], a["aggregates"]["single_turn_call"]["acc"]
    mt_t, mt_a = t["aggregates"]["task_success"]["acc"], a["aggregates"]["task_success"]["acc"]
    if st_t is not None and st_a:
        h["quality_ratio_single_turn"] = st_t / st_a
    if mt_t is not None and mt_a:
        h["quality_ratio_multi_turn"] = mt_t / mt_a
    ct, ca = (t.get("cost") or {}).get("usd_per_1k"), (a.get("cost") or {}).get("usd_per_1k")
    if ct is not None and ca:
        h["cost_ratio"] = ct / ca
    h["top_multi_turn_failure"] = top_failure(cases, "tuned", "multi_turn_base")
    h["complete"] = all(h.get(k) is not None for k in (
        "quality_ratio_single_turn", "quality_ratio_multi_turn", "cost_ratio", "top_multi_turn_failure"))
    return h


def top_failure(cases: pd.DataFrame, model: str, category: str) -> str | None:
    sub = cases[(cases["model"] == model) & (cases["category"] == category) & (~cases["passed"])]
    if sub.empty:
        return None
    return str(sub["label"].value_counts().idxmax())


def load_analysis() -> dict[str, Any]:
    return json.loads((REPORTS_DIR / "analysis.json").read_text(encoding="utf-8"))
