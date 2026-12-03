"""Figures: PNG at 1600 px wide + SVG, one fixed colour per model across all figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tle.config import all_eval_categories, load_config  # noqa: E402

WIDTH_IN, DPI = 10.0, 160  # 10 in x 160 dpi = 1600 px
FALLBACK = ["#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
plt.rcParams["svg.hashsalt"] = "toolcall-lora-eval"


def _colors(an: dict[str, Any]) -> dict[str, str]:
    out, i = {}, 0
    for m, d in an["models"].items():
        if d.get("color"):
            out[m] = d["color"]
        else:
            out[m] = FALLBACK[i % len(FALLBACK)]
            i += 1
    return out


def _save(fig: Any, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png, svg = out_dir / f"{name}.png", out_dir / f"{name}.svg"
    fig.savefig(png, dpi=DPI, metadata={"Software": None})
    fig.savefig(svg, metadata={"Date": None})
    plt.close(fig)
    return [png, svg]


def accuracy_vs_cost(an: dict[str, Any], out_dir: Path) -> list[Path]:
    col = _colors(an)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6), layout="constrained")
    plotted = 0
    for m, d in an["models"].items():
        acc = d["aggregates"]["single_turn_call"]["acc"]
        c = (d.get("cost") or {}).get("usd_per_1k")
        if acc is None or c is None or c <= 0:
            continue
        lo, hi = d["aggregates"]["single_turn_call"]["ci"]
        ax.errorbar([c], [100 * acc], yerr=[[100 * (acc - lo)], [100 * (hi - acc)]], fmt="o", ms=10,
                    color=col[m], capsize=4)
        ax.annotate(d["label"], (c, 100 * acc), textcoords="offset points", xytext=(8, 8), fontsize=11)
        plotted += 1
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1K cases (USD, log scale)")
    ax.set_ylabel("Single-turn call accuracy (%)")
    ax.set_title("Accuracy vs cost" + ("" if plotted else " (no model has both numbers yet)"))
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir, "accuracy_vs_cost")


def per_category(an: dict[str, Any], out_dir: Path) -> list[Path]:
    col = _colors(an)
    models = list(an["models"])
    cats = [c for c in all_eval_categories(include_optional=True)
            if any(c in an["models"][m]["per_category"] for m in models)]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6), layout="constrained")
    w = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        ys = [100 * (an["models"][m]["per_category"].get(c) or {}).get("acc", 0) for c in cats]
        ax.bar([x + i * w - 0.4 + w / 2 for x in range(len(cats))], ys, width=w, color=col[m],
               label=an["models"][m]["label"])
    ax.set_xticks(range(len(cats)), cats, rotation=40, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("BFCL accuracy per category")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out_dir, "per_category")


def failure_breakdown(an: dict[str, Any], out_dir: Path) -> list[Path]:
    labels = load_config("failure_map")["labels"]
    models = list(an["models"])
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6), layout="constrained")
    bottoms = [0] * len(models)
    for j, lab in enumerate(labels):
        ys = [an["models"][m]["failures"]["labels"].get(lab, 0) for m in models]
        if not any(ys):
            continue
        ax.bar([an["models"][m]["label"] for m in models], ys, bottom=bottoms, color=cmap(j), label=lab)
        bottoms = [b + y for b, y in zip(bottoms, ys, strict=True)]
    ax.set_ylabel("Failed cases")
    ax.set_title("Failure labels per model")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    return _save(fig, out_dir, "failure_breakdown")


def fixed_vs_regressed(an: dict[str, Any], out_dir: Path, model: str = "tuned") -> list[Path]:
    pc = an.get("paired", {}).get(model, {}).get("per_category", {})
    cats = [c for c, p in pc.items() if p.get("n_pairs")]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6), layout="constrained")
    if cats:
        color = an["models"].get(model, {}).get("color") or "#1f77b4"
        ax.barh(cats, [pc[c]["fixed"] for c in cats], color=color, label="fixed (base ✗ → tuned ✓)")
        ax.barh(cats, [-pc[c]["regressed"] for c in cats], color="#7f7f7f", label="regressed (base ✓ → tuned ✗)")
        ax.axvline(0, color="black", lw=0.8)
        ax.legend(frameon=False)
    ax.set_xlabel("Cases")
    ax.set_title("tuned vs base: fixed vs regressed per category" + ("" if cats else " (pending)"))
    ax.invert_yaxis()
    return _save(fig, out_dir, "fixed_vs_regressed")


def all_figures(an: dict[str, Any], out_dir: Path) -> list[Path]:
    paths = []
    for fn in (accuracy_vs_cost, per_category, failure_breakdown, fixed_vs_regressed):
        paths += fn(an, out_dir)
    return paths
