"""Merge the LoRA adapter into fp16 weights and (separately, on confirmation) push the adapter.

The merged folder must carry the base tokenizer, chat template and generation_config.json
(vLLM takes default sampling params from it, as it does for `base`), so base and tuned differ
only in weights.
"""

from __future__ import annotations

import filecmp
import logging
import shutil
from pathlib import Path

from tle.config import load_config, repo_path
from tle.runinfo import read_json, update_run_json

log = logging.getLogger(__name__)
# config.json comes from the base too: transformers 5.x writes `rope_parameters` instead of
# `rope_theta`, and the serve env's transformers 4.51 then falls back to Qwen3's default
# rope_theta 10000 instead of 1000000 (DECISIONS.md 29). The architecture is unchanged by LoRA.
COPY_FROM_BASE = ["config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                  "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"]


def copy_base_files(out_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Make every COPY_FROM_BASE file in out_dir a copy of the pinned base's file.

    Returns (copied, identical, removed): `removed` are files the base does not have (e.g. a
    chat_template.jinja written by the training stack), deleted so they cannot override the
    base's tokenizer_config.json template.
    """
    from huggingface_hub import snapshot_download

    cfg = load_config("train")
    base_dir = Path(snapshot_download(cfg["base_model"], revision=cfg.get("base_revision"),
                                      allow_patterns=COPY_FROM_BASE))
    copied, same, removed = [], [], []
    for name in COPY_FROM_BASE:
        src, dst = base_dir / name, out_dir / name
        if not src.exists():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
                removed.append(name)
            continue
        if dst.exists() and not dst.is_symlink() and filecmp.cmp(src, dst, shallow=False):
            same.append(name)
            continue
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
        copied.append(name)
    for req in ("config.json", "tokenizer_config.json"):  # BFCL --local-model-path requirement
        if not (out_dir / req).exists():
            raise FileNotFoundError(f"merged model is missing {req}")
    return copied, same, removed


def _record(train_run_id: str, out_dir: Path, copied: list[str], same: list[str], removed: list[str],
            **extra) -> None:
    run_dir = repo_path("runs") / train_run_id
    if (run_dir / "run.json").exists():
        update_run_json(run_dir, merged_dir=str(out_dir), merged_files_copied_from_base=copied,
                        merged_files_identical_to_base=same, merged_files_removed=removed, **extra)


def merge(train_run_id: str) -> Path:
    import torch
    from unsloth import FastLanguageModel

    cfg = load_config("train")
    adapter_dir = repo_path(cfg["paths"]["adapters"]) / train_run_id
    out_dir = repo_path(cfg["paths"]["merged"]) / train_run_id
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir), max_seq_length=cfg["max_seq_len"]["cap"], dtype=torch.float16,
        load_in_4bit=True,
    )
    model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
    copied, same, removed = copy_base_files(out_dir)
    _record(train_run_id, out_dir, copied, same, removed)
    log.info("Merged -> %s (copied from base: %s; removed: %s)", out_dir, copied, removed)
    return out_dir


def sync_merged(train_run_id: str, src: Path | None = None) -> Path:
    """Re-apply copy_base_files to merged weights that already exist.

    With `src` (e.g. a read-only Kaggle input), artifacts/merged/<id> is created with symlinks to
    src's files first, then the base files are copied over them. The weights are not touched.
    """
    cfg = load_config("train")
    out_dir = repo_path(cfg["paths"]["merged"]) / train_run_id
    if src is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in Path(src).iterdir():
            link = out_dir / f.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(f.resolve())
    copied, same, removed = copy_base_files(out_dir)
    _record(train_run_id, out_dir, copied, same, removed, merged_files_synced_after_merge=True)
    log.info("Synced %s (copied from base: %s; removed: %s)", out_dir, copied, removed)
    return out_dir


def push_adapter(train_run_id: str, repo_id: str, private: bool = True) -> str:
    """Upload the adapter folder (never merged weights). Outward-facing: CLI requires --yes."""
    import os

    from huggingface_hub import HfApi

    cfg = load_config("train")
    adapter_dir = repo_path(cfg["paths"]["adapters"]) / train_run_id
    card = adapter_dir / "README.md"
    if not card.exists():
        raise FileNotFoundError(f"write the model card first: python -m tle model-card {train_run_id}")
    api = HfApi(token=os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id,
                      commit_message=f"Adapter from training run {train_run_id}")
    run_dir = repo_path("runs") / train_run_id
    if (run_dir / "run.json").exists():
        update_run_json(run_dir, hub_adapter_id=repo_id, hub_private=private)
    return f"https://huggingface.co/{repo_id}"


def train_run(train_run_id: str) -> dict:
    return read_json(repo_path("runs") / train_run_id / "run.json")
