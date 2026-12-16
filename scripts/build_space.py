"""Assemble the Hugging Face Space bundle, and optionally upload it and the GGUFs.

    python scripts/build_space.py                      # -> build/space-bundle (run it locally from there)
    python scripts/build_space.py --push-models --yes  # upload artifacts/gguf/gguf/*Q4_K_M* + card (private)
    python scripts/build_space.py --push-space --yes   # live Docker Space (needs HF PRO since 2026-12)
    python scripts/build_space.py --push-static --yes  # free static Space: space_static/ (recorded runs)

Uploads use HF_WRITE_TOKEN; the Space gets the read-only HF_TOKEN as a secret so it can fetch
the private model repo. Repos are created private; making them public is done by hand on the Hub.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "build" / "space-bundle"
# The demo needs only these modules (no torch, BFCL or pandas).
TLE_FILES = ["__init__.py", "data/__init__.py", "data/chat_format.py", "data/normalize.py",
             "mcp_demo/__init__.py", "mcp_demo/agent.py", "mcp_demo/backends.py", "mcp_demo/server.py"]
STATIC_DIR = ROOT / "space_static"
STATIC_FILES = ["README.md", "index.html", "traces.json", "observations.json", "scenarios.json"]
GGUF_DIR = ROOT / "artifacts" / "gguf" / "gguf"
GGUF_FILES = ["qwen3-1.7b-tle-v2-Q4_K_M.gguf", "qwen3-1.7b-base-Q4_K_M.gguf",
              "qwen3-1.7b-tle-v2.manifest.json", "qwen3-1.7b-base.manifest.json"]


def build() -> Path:
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    shutil.copytree(ROOT / "space", BUNDLE, ignore=shutil.ignore_patterns("model_card.md", "__pycache__"))
    for rel in TLE_FILES:
        dst = BUNDLE / "tle" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "src" / "tle" / rel, dst)
    (BUNDLE / "start.sh").write_bytes((BUNDLE / "start.sh").read_bytes().replace(b"\r\n", b"\n"))
    return BUNDLE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="ishannnnn")
    ap.add_argument("--model-repo", default="qwen3-1.7b-toolcall-gguf")
    ap.add_argument("--space", default="toolcall-mcp-demo")
    ap.add_argument("--push-models", action="store_true")
    ap.add_argument("--push-space", action="store_true")
    ap.add_argument("--push-static", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirm uploads")
    a = ap.parse_args()

    bundle = build()
    print(f"bundle: {bundle}")
    if not (a.push_models or a.push_space or a.push_static):
        return
    if not a.yes:
        raise SystemExit("uploads are outward-facing: re-run with --yes")
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(ROOT / ".env")
    api = HfApi(token=os.environ["HF_WRITE_TOKEN"])
    model_id, space_id = f"{a.user}/{a.model_repo}", f"{a.user}/{a.space}"
    if a.push_models:
        api.create_repo(model_id, repo_type="model", private=True, exist_ok=True)
        card = ROOT / "space" / "model_card.md"
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=model_id)
        for f in GGUF_FILES:
            print(f"uploading {f} ...", flush=True)
            api.upload_file(path_or_fileobj=str(GGUF_DIR / f), path_in_repo=f, repo_id=model_id)
        print(f"https://huggingface.co/{model_id}")
    if a.push_space:
        api.create_repo(space_id, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
        api.add_space_variable(space_id, "MODEL_REPO", model_id)
        api.add_space_secret(space_id, "HF_TOKEN", os.environ["HF_TOKEN"])  # read-only token
        api.upload_folder(folder_path=str(bundle), repo_id=space_id, repo_type="space",
                          commit_message="Deploy demo bundle")
        print(f"https://huggingface.co/spaces/{space_id}")
    if a.push_static:
        api.create_repo(space_id, repo_type="space", space_sdk="static", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(STATIC_DIR), repo_id=space_id, repo_type="space",
                          allow_patterns=STATIC_FILES, commit_message="Deploy recorded demo")
        print(f"https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
