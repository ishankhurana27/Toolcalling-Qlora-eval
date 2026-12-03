"""Cost per 1K cases, training cost and break-even (SPEC "Metrics" / cost rules).

API: real token counts from BFCL result entries (output tokens include reasoning tokens) x list
price. Local: GPU $/hr x eval wall-clock hours / cases x 1000; wall time includes server
startup and excludes weight download. Prices come only from configs/pricing.yaml.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class MissingPrice(ValueError):
    pass


def api_price(pricing: dict[str, Any], bfcl_key: str) -> dict[str, Any]:
    p = pricing.get("api", {}).get(bfcl_key)
    if not p or p.get("input_usd_per_mtok") is None or p.get("output_usd_per_mtok") is None:
        raise MissingPrice(f"No API price for {bfcl_key} in configs/pricing.yaml")
    return p


def gpu_price(pricing: dict[str, Any], gpu_name: str | None) -> dict[str, Any]:
    p = pricing.get("gpu", {}).get(gpu_name or "")
    if not p or p.get("usd_per_hr") is None:
        raise MissingPrice(f"No $/hr for GPU '{gpu_name}' in configs/pricing.yaml (set usd_per_hr, as_of, source)")
    return p


def api_cost(cases: pd.DataFrame, price: dict[str, Any]) -> dict[str, Any]:
    tin, tout = float(cases["input_tokens"].sum()), float(cases["output_tokens"].sum())
    usd = tin / 1e6 * price["input_usd_per_mtok"] + tout / 1e6 * price["output_usd_per_mtok"]
    n = len(cases)
    return {
        "usd_total": usd, "cases": n, "usd_per_1k": usd / n * 1000 if n else None,
        "input_tokens": tin, "output_tokens": tout,
        "price_as_of": price.get("as_of"), "price_source": price.get("source"),
    }


def local_cost(runs: list[dict[str, Any]], pricing: dict[str, Any]) -> dict[str, Any]:
    """runs: [{"wall_time_s", "n_cases", "gpu_name", "gpu_count"}] for every run that fed the report."""
    usd = 0.0
    cases = 0
    hours = 0.0
    gpus = set()
    for r in runs:
        p = gpu_price(pricing, r["gpu_name"])
        h = r["wall_time_s"] / 3600
        usd += h * p["usd_per_hr"] * max(1, int(r.get("gpu_count") or 1))
        hours += h
        cases += int(r["n_cases"])
        gpus.add(r["gpu_name"])
    return {"usd_total": usd, "cases": cases, "usd_per_1k": usd / cases * 1000 if cases else None,
            "gpu_hours": hours, "gpus": sorted(gpus)}


def training_cost(train_run: dict[str, Any], pricing: dict[str, Any]) -> dict[str, Any]:
    gpu = (train_run.get("gpu") or {}).get("name")
    p = gpu_price(pricing, gpu)
    hours = float(train_run["wall_time_s"]) / 3600
    return {"usd": hours * p["usd_per_hr"], "gpu_hours": hours, "gpu": gpu}


def break_even_cases(training_usd: float, tuned_usd_per_case: float, api_usd_per_case: float) -> float | None:
    """Cases after which tuned (training + serving) is cheaper than the API. None if never."""
    saving = api_usd_per_case - tuned_usd_per_case
    if saving <= 0:
        return None
    return training_usd / saving
