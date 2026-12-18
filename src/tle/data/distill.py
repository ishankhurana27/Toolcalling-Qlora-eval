"""plain_answers slice (tuned_v3): the base model's own answers to plain questions.

`select_prompts` picks first-turn English prompts from oasst1 (Apache-2.0) deterministically.
`distill_plain` (Kaggle GPU, serve env) answers each one with the base model through vLLM, with
no tools in the prompt, thinking off, greedy decoding, and keeps only replies that finished
on their own. `build_sft` later pairs each answer with unrelated tools, so the fine-tune keeps
answering plain questions directly instead of declining them (DECISIONS.md 40, 41).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tle.config import load_config, repo_path

log = logging.getLogger(__name__)


def select_prompts(path: Path, flt: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """All oasst1 root prompts that pass the filter, deduplicated, in a seeded order."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    seen: set[str] = set()
    out = []
    for r in rows:
        if r.get("parent_id") is not None or r.get("role") != "prompter" or r.get("lang") != flt["lang"]:
            continue
        text = (r.get("text") or "").strip()
        if not (flt["min_chars"] <= len(text) <= flt["max_chars"]):
            continue
        if flt.get("no_code_fence") and "```" in text:
            continue
        if r.get("deleted") or (r.get("detoxify") or {}).get("toxicity", 0.0) > flt["max_toxicity"]:
            continue
        key = " ".join(text.lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": f"oasst-{r['message_id']}", "prompt": text})
    out.sort(key=lambda x: x["id"])
    random.Random(seed).shuffle(out)
    return out


def oasst_path(download: bool = True) -> Path:
    cfg = load_config("data")
    src = cfg["sources"]["oasst"]
    dest = repo_path(cfg["paths"]["raw"]) / "oasst"
    if download:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=src["repo_id"], filename=src["file"], repo_type="dataset",
                                    revision=src["revision"], local_dir=dest, token=False))
    return dest / src["file"]


def clean_reply(text: str) -> str | None:
    """Strip the reply; reject ones that contain a tool call or think tags."""
    t = (text or "").strip()
    if not t or "<tool_call>" in t or "<think>" in t or "</think>" in t:
        return None
    return t


def distill_plain(limit: int | None = None, port: int = 8011, concurrency: int = 16) -> dict[str, Any]:
    """Generate plain_answers.jsonl with the base model (vLLM on a GPU)."""
    from tle.data.chat_format import render_prompt
    from tle.eval.vllm_server import vllm_server
    from tle.runinfo import base_run_record, make_run_id, unique_run_dir, write_json

    cfg = load_config("data")
    pa = cfg["plain_answers"]
    gen = pa["generator"]
    mcfg = load_config("models")[gen["model_key"]]
    prompts = select_prompts(oasst_path(), pa["prompt_filter"], cfg["seed"])
    if limit:
        prompts = prompts[:limit]
    run_id, run_dir = unique_run_dir(make_run_id(gen["model_key"], "distill"))
    rec = base_run_record(run_id, "distill", status="running", model=mcfg["hf_id"],
                          revision=mcfg.get("hf_revision"), generator=gen, n_prompts=len(prompts))
    write_json(run_dir / "run.json", rec)

    url = f"http://127.0.0.1:{port}/v1/completions"
    model_ref = mcfg["hf_id"]

    def one(p: dict[str, Any]) -> dict[str, Any]:
        prompt = render_prompt([{"role": "user", "content": p["prompt"]}], [], no_think=bool(mcfg.get("no_think")))
        body = json.dumps({"model": model_ref, "prompt": prompt, "temperature": gen["temperature"],
                           "max_tokens": gen["max_tokens"], "stop": ["<|im_end|>", "<|endoftext|>"]}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            choice = json.loads(r.read())["choices"][0]
        return {**p, "raw": choice["text"], "finish_reason": choice.get("finish_reason")}

    t0 = time.time()
    server = vllm_server(model_ref, dtype=mcfg["dtype"], max_model_len=4096, host="127.0.0.1", port=port,
                         gpu_memory_utilization=0.9, num_gpus=1, log_path=run_dir / "logs" / "vllm.log",
                         timeout_s=900, revision=mcfg.get("hf_revision"))
    with server, ThreadPoolExecutor(concurrency) as ex:
        results = list(ex.map(one, prompts))
    kept, dropped = [], {"truncated": 0, "rejected": 0}
    for r in results:
        if r["finish_reason"] != "stop":
            dropped["truncated"] += 1
            continue
        reply = clean_reply(r["raw"])
        if reply is None:
            dropped["rejected"] += 1
            continue
        kept.append({"id": r["id"], "prompt": r["prompt"], "reply": reply})
    out = repo_path(pa["file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"prompts": len(prompts), "kept": len(kept), "dropped": dropped,
               "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1)}
    rec.update(status="done", result=summary)
    write_json(run_dir / "run.json", rec)
    log.info("plain answers: %s", summary)
    return summary
