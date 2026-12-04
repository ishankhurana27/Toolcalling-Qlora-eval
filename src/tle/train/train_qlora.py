"""QLoRA SFT with Unsloth + TRL (Linux + CUDA only).

APIs verified against the wheels pinned in requirements/train.txt (2026-12-02):
  unsloth.FastLanguageModel.from_pretrained(model_name, max_seq_length, dtype, load_in_4bit,
      revision, use_exact_model_name, ...)   4-bit = NF4 + double quant
  FastLanguageModel.get_peft_model(model, r, target_modules, lora_alpha, lora_dropout,
      use_gradient_checkpointing, random_state)
  trl.SFTConfig(dataset_text_field, max_length, packing, ...)   (trl 1.15: `max_length`)
  unsloth.chat_templates.train_on_responses_only(trainer, instruction_part, response_part)

Training text is rendered with tle.data.chat_format, which matches BFCL's QwenFCHandler.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from tle.config import load_config, model_cfg, repo_path
from tle.data.chat_format import EMPTY_THINK, render_training_text
from tle.runinfo import base_run_record, make_run_id, unique_run_dir, update_run_json, write_json

log = logging.getLogger(__name__)


def read_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def pick_max_seq_len(lengths: list[int], percentile: float, round_to: int, cap: int) -> int:
    s = sorted(lengths)
    k = min(len(s) - 1, max(0, math.ceil(percentile / 100 * len(s)) - 1))
    return min(cap, int(math.ceil(s[k] / round_to) * round_to))


def dtype_census(model) -> dict[str, int]:
    """Parameter counts by (trainable|frozen, dtype), for run.json."""
    out: dict[str, int] = {}
    for p in model.parameters():
        k = f"{'trainable' if p.requires_grad else 'frozen'}:{str(p.dtype).replace('torch.', '')}"
        out[k] = out.get(k, 0) + 1
    return out


def align_fp16_dtypes(model, torch) -> dict[str, int]:
    """On GPUs without bfloat16 (T4), make the model match fp16 mixed precision.

    The 2026-12-04 smoke run on a T4 found 392 LoRA weights in bfloat16 at train start, although the
    model was loaded with dtype=float16. fp16 AMP's GradScaler cannot unscale bfloat16 gradients
    ("_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'). Trainable
    weights become float32 master weights (what Unsloth's prepare_model_for_training does for fp16),
    frozen bfloat16 weights and 4-bit compute dtypes become float16. Returns what was changed.
    """
    changed = {"trainable_to_float32": 0, "frozen_bf16_to_float16": 0, "bnb_compute_bf16_to_float16": 0}
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
            changed["trainable_to_float32"] += 1
        elif not p.requires_grad and p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)
            changed["frozen_bf16_to_float16"] += 1
    for m in model.modules():
        if getattr(m, "compute_dtype", None) == torch.bfloat16:
            m.compute_dtype = torch.float16
            changed["bnb_compute_bf16_to_float16"] += 1
        qs = getattr(getattr(m, "weight", None), "quant_state", None)
        if qs is not None and getattr(qs, "dtype", None) == torch.bfloat16:
            qs.dtype = torch.float16
    return changed


def train(*, smoke: bool = False, resume: bool = False, run_id: str | None = None,
          overrides: dict[str, Any] | None = None) -> Path:
    import torch
    from datasets import Dataset
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    cfg = {**load_config("train"), **(overrides or {})}
    tuned_cfg, base_cfg = model_cfg("tuned"), model_cfg("base")
    if cfg["base_model"] != base_cfg["hf_id"] or tuned_cfg["hf_id"] != base_cfg["hf_id"]:
        raise ValueError("configs/train.yaml base_model must equal models.yaml base.hf_id and tuned.hf_id")
    no_think = bool(tuned_cfg.get("no_think", False))
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if (cfg["compute_dtype"] == "auto" and bf16) or cfg["compute_dtype"] == "bf16" else torch.float16

    if run_id and resume:
        run_dir = repo_path("runs") / run_id
    else:
        run_id, run_dir = unique_run_dir(make_run_id("tuned", "smoke" if smoke else "train"))
        write_json(run_dir / "run.json", base_run_record(run_id, "train_smoke" if smoke else "train",
                                                         model_key="tuned", overrides=overrides or {},
                                                         status="running"))
    ckpt_dir = repo_path(cfg["paths"]["checkpoints"]) / run_id

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"], revision=cfg.get("base_revision"), use_exact_model_name=True,
        max_seq_length=cfg["max_seq_len"]["cap"], dtype=dtype, load_in_4bit=cfg["quantization"]["load_in_4bit"],
    )

    limit = cfg["smoke"]["rows"] if smoke else None
    train_rows = read_rows(repo_path(cfg["paths"]["train"]), limit)
    val_rows = read_rows(repo_path(cfg["paths"]["val"]), 100 if smoke else None)
    texts = [render_training_text(r, no_think=no_think) for r in train_rows]
    vtexts = [render_training_text(r, no_think=no_think) for r in val_rows]
    lens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    msl_cfg = cfg["max_seq_len"]
    max_len = pick_max_seq_len(lens, msl_cfg["percentile"], msl_cfg["round_to"], msl_cfg["cap"])
    keep = [t for t, n in zip(texts, lens, strict=True) if n <= max_len]
    vlens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in vtexts]
    vkeep = [t for t, n in zip(vtexts, vlens, strict=True) if n <= max_len]
    update_run_json(run_dir, max_seq_len=max_len, train_rows=len(texts), train_rows_dropped_too_long=len(texts) - len(keep),
                    val_rows=len(vtexts), val_rows_dropped_too_long=len(vtexts) - len(vkeep),
                    token_len_p50=sorted(lens)[len(lens) // 2], token_len_max=max(lens),
                    compute_dtype=str(dtype).replace("torch.", ""), no_think=no_think)

    model = FastLanguageModel.get_peft_model(
        model, r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"], use_gradient_checkpointing=cfg["gradient_checkpointing"],
        random_state=cfg["seed"],
    )

    args = SFTConfig(
        output_dir=str(ckpt_dir), dataset_text_field="text", max_length=max_len, packing=cfg["packing"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]), lr_scheduler_type=cfg["lr_scheduler"],
        # transformers 5.x removed `warmup_ratio`; `warmup_steps` < 1 is read as a ratio of total steps.
        warmup_steps=float(cfg["warmup_ratio"]), weight_decay=cfg["weight_decay"], optim=cfg["optim"],
        num_train_epochs=cfg["num_train_epochs"], max_steps=cfg["smoke"]["max_steps"] if smoke else -1,
        fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16,
        logging_steps=cfg["logging_steps"], eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=cfg["save_total_limit"],
        load_best_model_at_end=not smoke, metric_for_best_model="eval_loss", greater_is_better=False,
        seed=cfg["seed"], data_seed=cfg["seed"], report_to="none",
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, args=args,
        train_dataset=Dataset.from_dict({"text": keep}), eval_dataset=Dataset.from_dict({"text": vkeep}),
        callbacks=[] if smoke else [EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])],
    )
    rm = cfg["response_masking"]
    response_part = rm["response_part"] + (EMPTY_THINK if no_think else "")
    trainer = train_on_responses_only(trainer, instruction_part=rm["instruction_part"], response_part=response_part)
    census_before = dtype_census(model)
    fixed = align_fp16_dtypes(model, torch) if dtype == torch.float16 else {}
    update_run_json(run_dir, param_dtypes_before_train=census_before, fp16_dtype_fixes=fixed,
                    param_dtypes_at_train=dtype_census(model))
    log.info("param dtypes before train: %s; fp16 fixes: %s", census_before, fixed)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    has_ckpt = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    out = trainer.train(resume_from_checkpoint=True if (resume and has_ckpt) else None)
    wall = time.monotonic() - t0
    steps = max(1, out.global_step)
    evals = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    adapter_dir = repo_path(cfg["paths"]["adapters"]) / run_id
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    update_run_json(
        run_dir, status="done", wall_time_s=round(wall, 1), global_step=out.global_step,
        seconds_per_step=round(wall / steps, 3), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        train_loss=out.training_loss, eval_losses=evals, adapter_dir=str(adapter_dir),
        val_loss_still_falling_at_end=len(evals) >= 2 and evals[-1] < evals[-2],
        best_checkpoint=trainer.state.best_model_checkpoint,
    )
    log.info("Training run %s done in %.0fs; adapter at %s", run_id, wall, adapter_dir)
    return run_dir
