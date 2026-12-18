"""Start llama.cpp `llama-server` processes for local runs (demo recording, MCP transfer test)."""

from __future__ import annotations

import subprocess
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def wait_healthy(url: str, secs: int = 180) -> None:
    for _ in range(secs):
        try:
            with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2):
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"llama-server at {url} did not become healthy")


@contextmanager
def llama_servers(exe: str | Path, models: dict[str, tuple[Path, int]], *, threads: int, ctx: int,
                  log_dir: Path, start: bool = True) -> Iterator[dict[str, str]]:
    """models: key -> (gguf path, port). Yields key -> OpenAI-style base URL. start=False reuses
    servers that are already running on those ports."""
    urls = {k: f"http://127.0.0.1:{port}/v1" for k, (_, port) in models.items()}
    procs, logs = [], []
    try:
        if start:
            log_dir.mkdir(parents=True, exist_ok=True)
            for k, (gguf, port) in models.items():
                log = open(log_dir / f"llama-{k}.log", "w")  # noqa: SIM115 (lives as long as the server)
                logs.append(log)
                procs.append(subprocess.Popen(
                    [str(exe), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port),
                     "-c", str(ctx), "-t", str(threads), "--parallel", "1"],
                    stdout=log, stderr=subprocess.STDOUT))
        for u in urls.values():
            wait_healthy(u)
        yield urls
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=30)
        for log in logs:
            log.close()
