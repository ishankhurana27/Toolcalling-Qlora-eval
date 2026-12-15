"""Fetch the two GGUFs from the model repo into models/ (HF_TOKEN is read from the env if the repo is private)."""

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = os.environ.get("MODEL_REPO", "ishannnnn/qwen3-1.7b-toolcall-gguf")
FILES = {"v2": "qwen3-1.7b-tle-v2-Q4_K_M.gguf", "base": "qwen3-1.7b-base-Q4_K_M.gguf"}

out = Path("models")
out.mkdir(exist_ok=True)
for name, filename in FILES.items():
    path = hf_hub_download(REPO, filename, revision=os.environ.get("MODEL_REVISION"))
    dst = out / f"{name}.gguf"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(path)
    except OSError:
        shutil.copy(path, dst)
    print(f"{name}: {filename} -> {dst}", flush=True)
