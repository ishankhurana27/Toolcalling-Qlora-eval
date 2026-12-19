"""Markdown tables from reports/analysis.json. Every number comes from there."""

from __future__ import annotations

from typing import Any

from tle.config import all_eval_categories, load_config

DASH = "n/a"


def pct(x: float | None, digits: int = 1) -> str:
    return DASH if x is None else f"{100 * x:.{digits}f}%"


def pct_ci(a: dict[str, Any] | None) -> str:
    if not a or a.get("acc") is None:
        return DASH
    lo, hi = a["ci"]
    ci = f" [{100 * lo:.1f}, {100 * hi:.1f}]" if lo is not None else ""
    miss = f" (missing: {', '.join(a['missing'])})" if a.get("missing") else ""
    return f"{100 * a['acc']:.1f}%{ci}{miss}"


def usd(x: float | None, digits: int = 2) -> str:
    return DASH if x is None else f"${x:,.{digits}f}"


def secs(x: float | None) -> str:
    return DASH if x is None else f"{x:.2f}s"


def pval(p: float | None) -> str:
    if p is None:
        return DASH
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _table(header: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def headline_text(an: dict[str, Any]) -> str:
    h = an.get("headline", {})
    ms = an["models"]
    api_label = ms.get("api", {}).get("label", "the API model")
    tuned_label = ms.get("tuned", {}).get("label", "The LoRA-tuned model")
    if not h.get("complete"):
        have = ", ".join(ms) or "none"
        return (f"_Headline pending: needs full `tuned` and `api` runs with costs. Models with results so far: {have}._")
    return (
        f"{tuned_label} reaches **{pct(h['quality_ratio_single_turn'])}** of {api_label}'s BFCL "
        f"single-turn call accuracy at **{pct(h['cost_ratio'])}** of its cost per 1K cases. "
        f"On multi-turn (`multi_turn_base`) it reaches **{pct(h['quality_ratio_multi_turn'])}**, "
        f"failing mainly on `{h['top_multi_turn_failure']}`."
    )


def main_table(an: dict[str, Any]) -> str:
    rows = []
    for _m, d in an["models"].items():
        a = d["aggregates"]
        lat = d.get("latency") or {}
        rows.append([
            d["label"],
            pct_ci(a["single_turn_call"]),
            pct_ci(a["irrelevance_detection"]),
            pct_ci(a["relevance_detection"]),
            pct_ci(a["task_success"]),
            usd((d.get("cost") or {}).get("usd_per_1k")),
            f"{secs(lat.get('p50_s'))} / {secs(lat.get('p95_s'))}" if lat else DASH,
        ])
    return _table(
        ["Model", "Single-turn call acc. [95% CI]", "Irrelevance", "Relevance",
         "Multi-turn task success", "Cost / 1K cases", "Latency p50 / p95"],
        rows, ["---"] + ["---:"] * 6,
    )


def secondary_table(an: dict[str, Any]) -> str:
    rows = []
    for _m, d in an["models"].items():
        fa, st = d.get("fn_arg", {}), (d.get("steps") or {})
        rows.append([
            d["label"], pct(fa.get("function_selection")), pct(fa.get("argument")),
            _fmt(st.get("passed", {}).get("mean_steps")), _fmt(st.get("failed", {}).get("mean_steps")),
            _fmt(st.get("all", {}).get("ratio_to_gt")),
            _fmt((d.get("latency") or {}).get("throughput_rps")),
            str(d.get("inference_errors", 0)),
        ])
    return _table(["Model", "Function selection", "Argument acc.", "Steps/task (passed)",
                   "Steps/task (failed)", "Steps / GT calls", "Throughput (req/s @16)", "Inference errors"], rows)


def _fmt(x: float | None, digits: int = 2) -> str:
    return DASH if x is None else f"{x:.{digits}f}"


def cost_table(an: dict[str, Any]) -> str:
    rows = []
    for _m, d in an["models"].items():
        c = d.get("cost") or {}
        if d.get("kind") == "api":
            basis = f"{c.get('input_tokens', 0):,.0f} in / {c.get('output_tokens', 0):,.0f} out tokens" if c else DASH
        else:
            basis = f"{c.get('gpu_hours', 0):.2f} GPU-h on {', '.join(c.get('gpus', []))}" if c else DASH
        rows.append([d["label"], str(c.get("cases", DASH)), basis, usd(c.get("usd_total"), 2), usd(c.get("usd_per_1k"), 3)])
    out = _table(["Model", "Cases", "Basis", "Total", "Per 1K cases"], rows, ["---", "---:", "---", "---:", "---:"])
    tr = an.get("training") or {}
    if tr.get("cost"):
        out += f"\n\nTraining (final run `{tr['run_id']}`): {tr['cost']['gpu_hours']:.2f} GPU-h on {tr['cost']['gpu']} = {usd(tr['cost']['usd'])}."
        t, a = an["models"].get("tuned", {}).get("cost"), an["models"].get("api", {}).get("cost")
        if t and a and t.get("usd_per_1k") is not None and a.get("usd_per_1k") is not None:
            from tle.analysis.cost import break_even_cases

            be = break_even_cases(tr["cost"]["usd"], t["usd_per_1k"] / 1000, a["usd_per_1k"] / 1000)
            out += (f" Break-even vs the API: {be:,.0f} cases." if be is not None
                    else " The tuned model is not cheaper per case than the API, so there is no break-even.")
    return out


def per_category_table(an: dict[str, Any]) -> str:
    models = list(an["models"])
    paired_models = [m for m in an.get("paired", {}) if m in an["models"]] or ["tuned"]
    cats = list(all_eval_categories(include_optional=True))

    def delta_cells(p: dict[str, Any]) -> list[str]:
        return [(f"{100 * p['delta']:+.1f}" if p.get("delta") is not None else DASH), pval(p.get("p"))]

    rows = []
    for c in cats:
        if not any(c in an["models"][m]["per_category"] for m in models):
            continue
        n = next((an["models"][m]["per_category"][c]["n"] for m in models if c in an["models"][m]["per_category"]), 0)
        row = [f"`{c}`", str(n)]
        row += [pct((an["models"][m]["per_category"].get(c) or {}).get("acc")) for m in models]
        for pm in paired_models:
            row += delta_cells(an.get("paired", {}).get(pm, {}).get("per_category", {}).get(c, {}))
        rows.append(row)
    for g, label in [("single_turn_call", "**Single-turn call**"), ("irrelevance_detection", "**Irrelevance**"),
                     ("relevance_detection", "**Relevance**"), ("task_success", "**Multi-turn task success**")]:
        row = [label, str(next((an["models"][m]["aggregates"][g]["n"] for m in models), 0))]
        row += [pct(an["models"][m]["aggregates"][g]["acc"]) for m in models]
        for pm in paired_models:
            row += delta_cells(an.get("paired", {}).get(pm, {}).get("aggregates", {}).get(g, {}))
        rows.append(row)
    header = ["Category", "Cases"] + [an["models"][m]["label"] for m in models]
    for pm in paired_models:
        header += [f"Δ {pm}−base (pts)", f"McNemar p ({pm})"]
    return _table(header, rows)


def failure_table(an: dict[str, Any]) -> str:
    labels = load_config("failure_map")["labels"]
    models = list(an["models"])
    rows = []
    for lab in labels:
        counts = [an["models"][m]["failures"]["labels"].get(lab, 0) for m in models]
        if not any(counts):
            continue
        cells = []
        for m, n in zip(models, counts, strict=True):
            tot = an["models"][m]["failures"]["n"]
            cells.append(f"{n} ({100 * n / tot:.0f}%)" if tot else "0")
        rows.append([f"`{lab}`"] + cells)
    rows.append(["**total failed**"] + [str(an["models"][m]["failures"]["n"]) for m in models])
    return _table(["Label"] + [an["models"][m]["label"] for m in models], rows)


def fixed_regressed_table(an: dict[str, Any], model: str = "tuned") -> str:
    pc = an.get("paired", {}).get(model, {}).get("per_category", {})
    rows = [[f"`{c}`", str(p["regressed"]), str(p["fixed"]), f"{p['fixed'] - p['regressed']:+d}"]
            for c, p in pc.items() if p.get("n_pairs")]
    if not rows:
        return f"_Needs paired `base` and `{model}` runs._"
    rows.sort(key=lambda r: -int(r[1]))  # regressions first
    return _table(["Category", f"Regressed (base ✓, {model} ✗)", f"Fixed (base ✗, {model} ✓)", "Net"], rows)


def repeats_table(an: dict[str, Any]) -> str:
    rows = []
    for label, r in an.get("repeats", {}).items():
        vals = [pct(r.get("primary"))] + [pct(x["acc"]) for x in r["repeats"]]
        rows.append([an["models"].get(label, {}).get("label", label), " / ".join(vals)])
    return _table(["Model", "multi_turn_base: run 1 / run 2 …"], rows, ["---", "---"]) if rows else "_No repeat runs yet._"


# ---------------- MCP transfer test (runs/<date>_mcp_transfer_*/summary.json) ----------------

def mcp_transfer_block(run: dict[str, Any] | None, summary: dict[str, Any] | None) -> str:
    if not run or not summary:
        return "_No completed MCP transfer run yet (`python scripts/run_mcp_transfer.py`)._"
    models, ref = summary["models"], summary["models"][0]
    others = [m for m in models if m != ref]
    pm, pr = summary["per_model"], summary["paired"]
    header = ["Kind", "n", *models]
    for m in others:
        header += [f"Δ {m}", "fixed / regressed", "McNemar p"]
    rows = []
    for k in [*summary["kinds"], "overall"]:
        def cell(m: str, k: str = k) -> dict[str, Any]:
            return pm[m]["overall"] if k == "overall" else pm[m]["by_kind"][k]
        row = [f"**{k}**" if k == "overall" else k, str(cell(ref)["n"]), *[pct_ci(cell(m)) for m in models]]
        for m in others:
            p = pr[m]["overall"] if k == "overall" else pr[m]["by_kind"][k]
            row += [f"{100 * p['delta']:+.1f}", f"{p['fixed']} / {p['regressed']}", pval(p["p"])]
        rows.append(row)
    beh_rows = [
        ["Tool tasks where it called a tool", *[pct(pm[m]["call_tasks_with_a_tool_call"]) for m in models]],
        ["No-call tasks without a call", *[pct(pm[m]["no_call_tasks_without_a_call"]) for m in models]],
        ["No-tool tasks answered with the decline", *[pct(pm[m]["answer_tasks_declined"]) for m in models]],
        ["Tool calls that returned an error", *[str(pm[m]["tool_errors"]) for m in models]],
        ["Calls to a tool that does not exist", *[str(pm[m]["unknown_tool_calls"]) for m in models]],
        ["Runs that ended without an answer",
         *[str(sum(v for r, v in pm[m]["stop_reasons"].items() if r != "answer")) for m in models]],
        ["Mean model turns per task", *[f"{pm[m]['mean_model_turns']:.2f}" for m in models]],
        ["p50 seconds per task (CPU, 4-bit)", *[secs(pm[m]["p50_seconds"]) for m in models]],
    ]
    s = run.get("settings", {})
    return "\n".join([
        f"Run `{run['run_id']}`: {run['n_tasks']} tasks from `{run['tasks_file']}` on our MCP server, "
        f"{s.get('quant')} GGUF on CPU (llama.cpp {run.get('runtime', {}).get('llama_cpp')}), temperature "
        f"{s.get('temperature')}, direct-answer fallback {'on' if s.get('direct_fallback') else 'off'}. "
        "Pass rate with bootstrap 95% CI; Δ in points; exact McNemar against "
        f"`{ref}`. Rules: [DECISIONS.md](DECISIONS.md) 39."
        + (" `+sys` = the same model with the system prompt from `configs/data.yaml`, which tells it to "
           "answer plain questions itself when no tool fits (DECISIONS.md 42)."
           if any(c.get("system_prompt") for c in run.get("conditions", {}).values()) else ""),
        "",
        _table(header, rows),
        "",
        _table(["Behaviour", *models], beh_rows),
    ])
