"""Latency (concurrency 1) and throughput (concurrency 16, local only) on 200 fixed cases.

Requests go through BFCL's own handler for the model key (same prompt building and the same
endpoint call as the accuracy runs). Local models are served by a standalone vLLM with the
same dtype and max length as the accuracy runs.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tle import bfcl as B
from tle.config import load_config, model_cfg, repo_path
from tle.runinfo import base_run_record, make_run_id, unique_run_dir, update_run_json, write_json

log = logging.getLogger(__name__)
WARMUP = 5


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation with largest remainder, at least 1 per category."""
    total = sum(sizes.values())
    raw = {c: n * s / total for c, s in sizes.items()}
    out = {c: max(1, math.floor(v)) for c, v in raw.items()}
    rest = n - sum(out.values())
    for c in sorted(raw, key=lambda c: raw[c] - math.floor(raw[c]), reverse=True):
        if rest <= 0:
            break
        out[c] += 1
        rest -= 1
    return out


def select_latency_cases(sizes: dict[str, list[str]], n: int, seed: int) -> dict[str, list[str]]:
    alloc = allocate({c: len(ids) for c, ids in sizes.items()}, n)
    rng = random.Random(seed)
    return {c: sorted(rng.sample(sorted(ids), alloc[c])) for c, ids in sizes.items()}


def latency_cases() -> dict[str, list[str]]:
    """Frozen case ids (configs/latency_cases.json); generated once from the installed BFCL."""
    cfg = load_config("eval")["latency"]
    path = repo_path(cfg["cases_file"])
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    groups = load_config("eval")["groups"]["single_turn_call"]
    sizes = {c: [e["id"] for e in B.load_entries(c)] for c in groups}
    picked = select_latency_cases(sizes, int(cfg["n_cases"]), int(cfg["seed"]))
    path.write_text(json.dumps(picked, indent=2) + "\n", encoding="utf-8")
    return picked


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_latency(model_key: str, *, local_model_path: str | None = None, label: str | None = None,
                yes: bool = False) -> Path | None:
    B.assert_bfcl_version()
    B.ensure_bfcl_env()
    mcfg, ecfg = model_cfg(model_key), load_config("eval")
    lcfg = ecfg["latency"]
    if mcfg["kind"] == "api" and not yes:
        print(f"[cost] Latency run sends {lcfg['n_cases'] + WARMUP} paid API requests. Re-run with --yes to confirm.")
        return None
    ids = latency_cases()
    entries = []
    for cat, wanted in ids.items():
        by_id = {e["id"]: e for e in B.load_entries(cat)}
        entries += [by_id[i] for i in wanted]

    run_id, run_dir = unique_run_dir(make_run_id(label or model_key, "latency"))
    write_json(run_dir / "run.json", base_run_record(run_id, "latency", model_key=model_key,
                                                     model_label=label or model_key,
                                                     bfcl_key=mcfg["bfcl_key"], n_cases=len(entries),
                                                     local_model_path=local_model_path))
    handler = B.build_handler(mcfg["bfcl_key"])

    def one(entry: dict[str, Any]) -> float:
        e = copy.deepcopy(entry)
        t = time.perf_counter()
        handler.inference(e, include_input_log=False, exclude_state_log=True)
        return time.perf_counter() - t

    def measure() -> dict[str, Any]:
        for e in entries[:WARMUP]:
            one(e)
        lat = [one(e) for e in entries]
        res: dict[str, Any] = {"n": len(lat), "p50_s": percentile(lat, 0.5), "p95_s": percentile(lat, 0.95),
                               "mean_s": statistics.fmean(lat), "latencies_s": lat}
        if mcfg["kind"] == "local":
            conc = int(lcfg["concurrency_throughput"])
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as pool:
                list(pool.map(one, entries))
            wall = time.perf_counter() - t
            res.update({"throughput_concurrency": conc, "throughput_rps": len(entries) / wall,
                        "throughput_wall_s": wall})
        return res

    if mcfg["kind"] == "local":
        from tle.eval.vllm_server import vllm_server

        served = local_model_path or mcfg["hf_id"]
        os.environ["LOCAL_SERVER_ENDPOINT"] = ecfg["vllm"]["host"]
        os.environ["LOCAL_SERVER_PORT"] = str(ecfg["vllm"]["port"])
        with vllm_server(served, dtype=mcfg["dtype"], max_model_len=int(mcfg["max_model_len"]),
                         host=ecfg["vllm"]["host"], port=int(ecfg["vllm"]["port"]),
                         gpu_memory_utilization=float(ecfg["vllm"]["gpu_memory_utilization"]),
                         num_gpus=int(ecfg["vllm"]["num_gpus"]), log_path=run_dir / "logs" / "vllm.log",
                         timeout_s=float(ecfg["vllm"]["startup_timeout_s"])):
            handler.spin_up_local_server(
                num_gpus=int(ecfg["vllm"]["num_gpus"]),
                gpu_memory_utilization=float(ecfg["vllm"]["gpu_memory_utilization"]),
                backend="vllm", skip_server_setup=True, local_model_path=local_model_path,
            )
            result = measure()
    else:
        result = measure()

    write_json(run_dir / "latency.json", result)
    update_run_json(run_dir, status="done",
                    latency_summary={k: v for k, v in result.items() if k != "latencies_s"})
    return run_dir
