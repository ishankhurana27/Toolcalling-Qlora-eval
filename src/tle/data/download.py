"""Download the pinned dataset revisions from the Hugging Face Hub."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from tle.config import load_config, load_dotenv_if_present, repo_path

log = logging.getLogger(__name__)


def download_sources() -> dict[str, dict]:
    """Fetch every enabled source at its pinned revision into data/raw/<name>/."""
    from huggingface_hub import hf_hub_download

    load_dotenv_if_present()
    cfg = load_config("data")
    token = os.environ.get("HF_TOKEN") or None
    raw_dir = repo_path(cfg["paths"]["raw"])
    out: dict[str, dict] = {}
    for name, src in cfg["sources"].items():
        if not src.get("enabled", True):
            log.info("Skipping %s (disabled in configs/data.yaml)", name)
            continue
        if src.get("gated") and not token:
            raise RuntimeError(
                f"{src['repo_id']} is gated: set HF_TOKEN in .env and accept the dataset terms on "
                f"https://huggingface.co/datasets/{src['repo_id']}"
            )
        dest = raw_dir / name
        path = hf_hub_download(
            repo_id=src["repo_id"], filename=src["file"], repo_type="dataset",
            revision=src["revision"], token=token, local_dir=dest,
        )
        log.info("Downloaded %s@%s -> %s", src["repo_id"], src["revision"][:8], path)
        out[name] = {"repo_id": src["repo_id"], "revision": src["revision"], "path": str(Path(path))}
    return out
