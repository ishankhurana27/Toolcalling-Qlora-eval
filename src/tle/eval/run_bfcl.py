"""Wrap `bfcl generate` + `bfcl evaluate` for one model key into runs/<run_id>/.

- Every run writes to its own runs/<run_id>/result and runs/<run_id>/score (base and tuned
  share one BFCL key, so BFCL's default result/ folder is never used).
- Category case counts are asserted against the installed package before anything runs.
- Local models: we start vLLM ourselves and pass --skip-server-setup (see vllm_server.py).
- Sampling settings are never overridden; the effective values are recorded in run.json.
- API runs refuse to start without explicit confirmation (`--yes`), after printing a cost projection.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tle import bfcl as B
from tle.config import REPO_ROOT, all_eval_categories, load_config, model_cfg, repo_path
from tle.runinfo import (
    base_run_record,
    iter_runs,
    make_run_id,
    unique_run_dir,
    update_run_json,
    write_json,
)

log = logging.getLogger(__name__)

INFERENCE_ERROR_PREFIX = "Error during inference"


def rel_to_root(p: Path) -> str:
    """BFCL resolves --result-dir/--score-dir relative to BFCL_PROJECT_ROOT (= repo root)."""
    return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def build_generate_cmd(
    bfcl_key: str, categories: list[str], result_dir_rel: str, *, kind: str,
    num_threads: int | None = None, num_gpus: int = 1, gpu_memory_utilization: float = 0.9,
    local_model_path: str | None = None, dev: bool = False, include_input_log: bool = False,
) -> list[str]:
    cmd = B.bfcl_cli() + ["generate", "--model", bfcl_key, "--test-category", ",".join(categories),
                          "--result-dir", result_dir_rel]
    if kind == "local":
        cmd += ["--backend", "vllm", "--num-gpus", str(num_gpus),
                "--gpu-memory-utilization", str(gpu_memory_utilization), "--skip-server-setup"]
        if local_model_path:
            cmd += ["--local-model-path", local_model_path]
    elif num_threads:
        cmd += ["--num-threads", str(num_threads)]
    if dev:
        cmd += ["--run-ids"]
    if include_input_log:
        cmd += ["--include-input-log"]
    return cmd


def build_evaluate_cmd(
    bfcl_key: str, categories: list[str], result_dir_rel: str, score_dir_rel: str, *, partial: bool
) -> list[str]:
    cmd = B.bfcl_cli() + ["evaluate", "--model", bfcl_key, "--test-category", ",".join(categories),
                          "--result-dir", result_dir_rel, "--score-dir", score_dir_rel]
    if partial:
        cmd += ["--partial-eval"]
    return cmd


def assert_category_counts(categories: list[str]) -> dict[str, int]:
    expected = all_eval_categories(include_optional=True)
    got: dict[str, int] = {}
    for cat in categories:
        if cat not in expected:
            raise ValueError(f"Category '{cat}' is not in configs/eval.yaml")
        n = len(B.load_entries(cat))
        if n != expected[cat]:
            raise AssertionError(f"{cat}: installed bfcl-eval has {n} cases, configs/eval.yaml expects {expected[cat]}")
        got[cat] = n
    return got


def _run_logged(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("$ %s", " ".join(cmd))
    # Tee: the full output goes to the log file and is also echoed, so progress bars are visible
    # in a notebook while the run is going.
    with log_path.open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            f.write(line)
            f.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()


def count_result_entries(result_dir: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for path in result_dir.rglob("BFCL_v4_*_result.json"):
        cat = path.name[len("BFCL_v4_") : -len("_result.json")]
        n = errs = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                n += 1
                res = json.loads(line).get("result")
                if isinstance(res, str) and res.startswith(INFERENCE_ERROR_PREFIX):
                    errs += 1
        out[cat] = {"cases": n, "inference_errors": errs}
    return out


def project_api_cost(model_key: str) -> dict[str, Any] | None:
    """Full-run projection from the latest dev run: per-category tokens per case x full case count."""
    from tle.analysis.parse_scores import load_run_cases

    pricing = load_config("pricing")["api"]
    bfcl_key = model_cfg(model_key)["bfcl_key"]
    price = pricing.get(bfcl_key)
    devs = [(d, r) for d, r in iter_runs() if r.get("model_key") == model_key and r.get("kind") == "dev"]
    if not devs or not price:
        return None
    run_dir, rec = devs[-1]
    cases = load_run_cases(run_dir)
    full = all_eval_categories(include_optional=True)
    proj_in = proj_out = dev_in = dev_out = 0.0
    for cat, g in cases.groupby("category"):
        dev_in += g["input_tokens"].sum()
        dev_out += g["output_tokens"].sum()
        proj_in += g["input_tokens"].mean() * full.get(cat, 0)
        proj_out += g["output_tokens"].mean() * full.get(cat, 0)
    usd = lambda i, o: i / 1e6 * price["input_usd_per_mtok"] + o / 1e6 * price["output_usd_per_mtok"]  # noqa: E731
    return {
        "from_dev_run": rec["run_id"],
        "dev_cost_usd": round(usd(dev_in, dev_out), 4),
        "projected_full_usd_per_category_scaling": round(usd(proj_in, proj_out), 2),
        "projected_full_usd_spec_formula": round(usd(dev_in, dev_out) / 0.15, 2),
        "price": price,
    }


def run_eval(
    model_key: str, *, dev: bool = False, categories: list[str] | None = None, tag: str | None = None,
    label: str | None = None, repeat: int = 1, local_model_path: str | None = None,
    train_run_id: str | None = None, yes: bool = False, dry_run: bool = False,
) -> Path | None:
    B.assert_bfcl_version()
    env_vars = B.ensure_bfcl_env()
    mcfg = model_cfg(model_key)
    ecfg = load_config("eval")
    bfcl_key = mcfg["bfcl_key"]
    if bfcl_key not in B.supported_model_keys():
        raise KeyError(f"{bfcl_key} is not a model key in the installed bfcl-eval")
    kind = mcfg["kind"]

    cats = categories or list(all_eval_categories())
    counts = assert_category_counts(cats)
    if dev:
        from tle.eval.dev_subset import (
            build_dev_subset,
            dev_subset_path,
            read_dev_subset,
            write_dev_subset,
        )

        path = dev_subset_path()
        subset = read_dev_subset(path) if path.exists() else {}
        if set(subset) != set(cats):
            subset = build_dev_subset({c: counts[c] for c in cats})
            write_dev_subset(subset, path)
        n_cases = sum(len(v) for v in subset.values())
    else:
        n_cases = sum(counts.values())

    if kind == "local" and model_key == "tuned":
        local_model_path = local_model_path or mcfg.get("local_model_path")
        if not local_model_path or "REPLACE" in local_model_path:
            raise ValueError("tuned needs --local-model-path artifacts/merged/<train_run_id>")
    if kind == "local" and local_model_path and not repo_path(local_model_path).is_dir():
        raise FileNotFoundError(f"local model path not found: {local_model_path}")

    if kind == "api":
        if not os.environ.get(mcfg.get("env_key", "")):
            if not dry_run:
                raise RuntimeError(f"{mcfg.get('env_key')} is not set (put it in .env)")
            print(f"[dry-run] WARNING: {mcfg.get('env_key')} is not set")
        proj = project_api_cost(model_key)
        print(f"[cost] API run: {model_key} ({bfcl_key}), {'dev subset' if dev else 'FULL'}: {n_cases} cases")
        print(f"[cost] projection: {json.dumps(proj) if proj else 'no dev run yet: run the dev subset first to get a projection'}")
        if not yes:
            print("[cost] Not started. Re-run with --yes after the developer confirms the spend.")
            return None

    suffix = "dev" if dev else (tag or (f"mt{repeat}" if repeat > 1 else None))
    run_id = make_run_id(label or model_key, suffix)
    if dry_run:
        print(f"[dry-run] run_id={run_id} cases={n_cases}")
        return None
    run_id, run_dir = unique_run_dir(run_id)
    result_dir, score_dir, logs = run_dir / "result", run_dir / "score", run_dir / "logs"

    temperature = B.default_temperature()
    record = base_run_record(
        run_id, "dev" if dev else "full",
        model_key=model_key, model_label=label or model_key, bfcl_key=bfcl_key,
        categories=cats, expected_counts=counts, n_cases=n_cases, repeat=repeat,
        local_model_path=local_model_path, train_run_id=train_run_id, bfcl_env=env_vars,
        sampling={
            "temperature": temperature,
            "temperature_source": "bfcl generate default (flag never passed)",
            "max_tokens": "BFCL OSS handler: min(4096, max_position_embeddings - prompt_tokens - 2)"
            if kind == "local" else "provider default (BFCL handler sets none)",
            "other": "vLLM defaults from the model's generation_config.json (same as BFCL's launcher)"
            if kind == "local" else "BFCL handler defaults",
        },
        status="running",
    )
    write_json(run_dir / "run.json", record)

    gen_cmd = build_generate_cmd(
        bfcl_key, cats, rel_to_root(result_dir), kind=kind,
        num_threads=mcfg.get("num_threads"), num_gpus=ecfg["vllm"]["num_gpus"],
        gpu_memory_utilization=ecfg["vllm"]["gpu_memory_utilization"],
        local_model_path=local_model_path, dev=dev, include_input_log=dev,
    )
    env = {**os.environ, "LOCAL_SERVER_ENDPOINT": ecfg["vllm"]["host"], "LOCAL_SERVER_PORT": str(ecfg["vllm"]["port"])}

    server_info: dict[str, Any] = {}
    t0 = time.monotonic()
    if kind == "local":
        from tle.eval.vllm_server import vllm_server

        if not local_model_path:  # weights download is excluded from wall time
            from huggingface_hub import snapshot_download

            # vLLM and BFCL's tokenizer both load `main`; record the snapshot actually used.
            snap = Path(snapshot_download(mcfg["hf_id"]))
            update_run_json(run_dir, hf_snapshot_sha=snap.name,
                            hf_snapshot_matches_pin=snap.name == mcfg.get("hf_revision"))
            t0 = time.monotonic()
        served = local_model_path or mcfg["hf_id"]
        with vllm_server(
            served, dtype=mcfg["dtype"], max_model_len=int(mcfg["max_model_len"]),
            host=ecfg["vllm"]["host"], port=int(ecfg["vllm"]["port"]),
            gpu_memory_utilization=float(ecfg["vllm"]["gpu_memory_utilization"]),
            num_gpus=int(ecfg["vllm"]["num_gpus"]), log_path=logs / "vllm.log",
            timeout_s=float(ecfg["vllm"]["startup_timeout_s"]),
        ) as server_info:
            rc = _run_logged(gen_cmd, logs / "generate.log", env)
    else:
        rc = _run_logged(gen_cmd, logs / "generate.log", env)
    wall = time.monotonic() - t0
    update_run_json(run_dir, generate_cmd=gen_cmd, generate_returncode=rc, wall_time_s=round(wall, 2),
                    wall_time_note="includes vLLM startup, excludes weight download",
                    vllm=server_info.get("cmd") if server_info else None,
                    vllm_startup_s=server_info.get("startup_s") if server_info else None)
    if rc != 0:
        update_run_json(run_dir, status="generate_failed")
        raise RuntimeError(f"bfcl generate failed (rc={rc}); see {logs / 'generate.log'}")

    t1 = time.monotonic()
    eval_cmd = build_evaluate_cmd(bfcl_key, cats, rel_to_root(result_dir), rel_to_root(score_dir), partial=dev)
    rc = _run_logged(eval_cmd, logs / "evaluate.log", env)
    entries = count_result_entries(result_dir)
    update_run_json(run_dir, evaluate_cmd=eval_cmd, evaluate_returncode=rc,
                    evaluate_time_s=round(time.monotonic() - t1, 2), result_counts=entries,
                    status="done" if rc == 0 else "evaluate_failed")
    if rc != 0:
        raise RuntimeError(f"bfcl evaluate failed (rc={rc}); see {logs / 'evaluate.log'}")
    if not dev:
        short = {c: (entries.get(c, {}).get("cases", 0), counts[c]) for c in cats
                 if entries.get(c, {}).get("cases", 0) != counts[c]}
        if short:
            raise AssertionError(f"result files incomplete (got, expected): {short}")
    log.info("Run %s done: %s", run_id, run_dir)
    return run_dir
