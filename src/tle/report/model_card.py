"""Hub model card for the adapter, generated from run.json, data/manifest.json and analysis.json."""

from __future__ import annotations

import json
from pathlib import Path

from tle.config import REPORTS_DIR, load_config, repo_path
from tle.report import tables as T
from tle.runinfo import read_json


def write_model_card(train_run_id: str) -> Path:
    tcfg = load_config("train")
    tuned = load_config("models")["tuned"]
    fmt = f"BFCL `{tuned['bfcl_key']}` handler" + (
        " (BFCL's `Qwen/Qwen3-1.7B-FC` QwenFCHandler with thinking disabled: the prompt ends with an "
        "empty `<think>` block)" if tuned.get("no_think") else "")
    tr = read_json(repo_path("runs") / train_run_id / "run.json")
    manifest_p = repo_path("data/manifest.json")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    an_p = REPORTS_DIR / "analysis.json"
    an = json.loads(an_p.read_text(encoding="utf-8")) if an_p.exists() else None
    dec = manifest.get("decontamination", {})
    sources = ", ".join(
        "{}@{} ({})".format(v.get("repo_id"), (v.get("revision") or "")[:8], v.get("license"))
        for v in manifest.get("sources", {}).values() if v.get("enabled", True)
    )
    lines = [
        "---",
        f"base_model: {tcfg['base_model']}",
        "library_name: peft",
        "license: apache-2.0",
        "tags: [function-calling, tool-use, qlora, bfcl]",
        "---",
        "",
        f"# {tcfg['base_model'].split('/')[-1]} function-calling LoRA (`{train_run_id}`)",
        "",
        "QLoRA adapter trained for BFCL-style function calling. Built and evaluated with "
        f"toolcall-lora-eval. Prompt format: {fmt}.",
        "",
        "## Training data",
        "",
        f"- Rows: {json.dumps(manifest.get('row_counts', {}).get('train', {}))}; negatives share "
        f"{manifest.get('negatives_share_train', 'n/a')}",
        f"- Sources: {sources}",
        f"- Decontaminated against every BFCL test prompt in bfcl-eval: removed {json.dumps(dec.get('removed_by_rule', {}))}",
        "",
        "## Hyperparameters",
        "",
        f"- 4-bit NF4 + double quant, LoRA r={tcfg['lora']['r']}, alpha={tcfg['lora']['alpha']}, "
        f"dropout={tcfg['lora']['dropout']}, targets {', '.join(tcfg['lora']['target_modules'])}",
        f"- LR {tcfg['learning_rate']} {tcfg['lr_scheduler']}, warmup {tcfg['warmup_ratio']}, "
        f"effective batch {tcfg['per_device_train_batch_size'] * tcfg['gradient_accumulation_steps']}, "
        f"max length {tr.get('max_seq_len')}, epochs {tcfg['num_train_epochs']}, seed {tcfg['seed']}",
        f"- Compute: {tr.get('gpu', {}).get('name')}, {tr.get('wall_time_s')} s, {tr.get('global_step')} steps, "
        f"peak VRAM {tr.get('peak_vram_gb')} GB, {tr.get('compute_dtype')}",
        "",
        "## BFCL results",
        "",
        T.main_table(an) if an else "_Pending evaluation._",
        "",
        "## Limitations",
        "",
        "Single training seed. Evaluated only on BFCL Python single-turn and multi-turn base categories. "
        "Can regress on knowing when not to call a tool; see the irrelevance column.",
        "",
    ]
    out = repo_path(tcfg["paths"]["adapters"]) / train_run_id / "README.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
