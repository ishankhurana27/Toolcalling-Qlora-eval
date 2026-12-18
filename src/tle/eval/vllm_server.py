"""Start / stop a vLLM OpenAI-compatible server ourselves.

Why not BFCL's own launcher: in bfcl-eval 2026.3.23 it hard-codes `--dtype` to the handler
default (bfloat16, unsupported on T4/V100) and passes no `--max-model-len`, so vLLM tries to
reserve Qwen3's full 262K context and fails on a 16-24 GB GPU. We start vLLM with the same
flags BFCL would use plus those two, then call `bfcl generate --skip-server-setup`
(the fallback listed in SPEC "Risks and fallbacks"). See DECISIONS.md.
"""

from __future__ import annotations

import logging
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)


def vllm_serve_cmd(
    model: str, *, dtype: str, max_model_len: int, port: int, gpu_memory_utilization: float,
    num_gpus: int, revision: str | None = None,
) -> list[str]:
    # Same flags as BFCL's base_oss_handler.spin_up_local_server, plus --max-model-len, plus
    # --disable-log-requests (logging only: per-request prompt logs made vllm.log 20 MB on the
    # 576-case dev run, which a full run would push past GitHub's 100 MB file limit).
    # The served model name defaults to `model`, which is exactly what BFCL's handler sends.
    pin = ["--revision", revision, "--tokenizer-revision", revision] if revision else []
    return [
        "vllm", "serve", model, *pin,
        "--port", str(port),
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--tensor-parallel-size", str(num_gpus),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--trust-remote-code",
        "--disable-log-requests",
    ]


def wait_ready(host: str, port: int, timeout_s: float, proc: subprocess.Popen | None = None) -> float:
    url = f"http://{host}:{port}/v1/models"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}; see the vLLM log")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM not ready at {url} after {timeout_s}s")


@contextmanager
def vllm_server(
    model: str, *, dtype: str, max_model_len: int, host: str, port: int,
    gpu_memory_utilization: float, num_gpus: int, log_path: Path, timeout_s: float,
    revision: str | None = None,
) -> Iterator[dict]:
    cmd = vllm_serve_cmd(
        model, dtype=dtype, max_model_len=max_model_len, port=port,
        gpu_memory_utilization=gpu_memory_utilization, num_gpus=num_gpus, revision=revision,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Starting: %s", " ".join(cmd))
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
        try:
            startup = wait_ready(host, port, timeout_s, proc)
            log.info("vLLM ready in %.1fs", startup)
            yield {"cmd": cmd, "startup_s": startup}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
