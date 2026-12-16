"""Record the static demo: run every scenario through base and v2 (4-bit GGUF, llama.cpp, CPU),
both driving our MCP server, and write the full traces to space_static/traces.json.

    python scripts/record_demo.py                  # starts two llama-servers, records, stops them
    python scripts/record_demo.py --no-start       # reuse servers already on --v2-url / --base-url

The scenarios are fixed in space_static/scenarios.json before recording; all of them are written
out, whatever the outcome. Same settings as the live app: temperature 0, max_tokens 384,
max_steps 5, direct-answer fallback on for v2 only (the decline it replaces is kept).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import anyio
from mcp import Client

from tle.mcp_demo.agent import ask
from tle.mcp_demo.backends import OpenAICompletionsBackend
from tle.mcp_demo.server import build_server

ROOT = Path(__file__).resolve().parents[1]
GGUF_DIR = ROOT / "artifacts" / "gguf" / "gguf"
MODELS = {  # key: (label, gguf file, manifest, port)
    "base": ("Qwen3-1.7B (base)", "qwen3-1.7b-base-Q4_K_M.gguf", "qwen3-1.7b-base.manifest.json", 8082),
    "v2": ("Qwen3-1.7B + LoRA v2 (fine-tuned)", "qwen3-1.7b-tle-v2-Q4_K_M.gguf",
           "qwen3-1.7b-tle-v2.manifest.json", 8081),
}
SETTINGS = {"temperature": 0, "max_tokens": 384, "max_steps": 5, "context": 4096,
            "direct_fallback": "v2 only", "quant": "Q4_K_M"}


def _git() -> dict:
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "space_static/scenarios.json"],
                           cwd=ROOT, capture_output=True, text=True).stdout
    return {"commit": head.strip(), "dirty": bool(dirty.strip())}


def _wait(url: str, secs: int = 180) -> None:
    for _ in range(secs):
        try:
            with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2):
                return
        except Exception:
            time.sleep(1)
    raise SystemExit(f"llama-server at {url} did not become healthy")


def _tools() -> list[dict]:
    async def go():
        async with Client(build_server()) as c:
            return (await c.list_tools()).tools
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in anyio.run(go)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-server", default=str(ROOT / "build" / "llama-cpp-win-b13304" / "llama-server.exe"))
    ap.add_argument("--llama-build", default="b13304", help="recorded in the metadata")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scenarios", default=str(ROOT / "space_static" / "scenarios.json"))
    ap.add_argument("--out", default=str(ROOT / "space_static" / "traces.json"))
    ap.add_argument("--no-start", action="store_true")
    a = ap.parse_args()

    urls = {k: f"http://127.0.0.1:{m[3]}/v1" for k, m in MODELS.items()}
    procs = []
    if not a.no_start:
        for k, (_, gguf, _, port) in MODELS.items():
            log = open(ROOT / "build" / f"llama-{k}.log", "w")  # noqa: SIM115 (lives as long as the server)
            procs.append(subprocess.Popen(
                [a.llama_server, "-m", str(GGUF_DIR / gguf), "--host", "127.0.0.1", "--port", str(port),
                 "-c", str(SETTINGS["context"]), "-t", str(a.threads), "--parallel", "1"],
                stdout=log, stderr=subprocess.STDOUT))
    try:
        for u in urls.values():
            _wait(u)
        backends = {k: OpenAICompletionsBackend(u, "local", max_tokens=SETTINGS["max_tokens"], timeout=300)
                    for k, u in urls.items()}
        scenarios = json.loads(Path(a.scenarios).read_text(encoding="utf-8"))["scenarios"]
        out_scen = []
        for sc in scenarios:
            runs = {}
            for k in MODELS:
                server = build_server()  # one server per (scenario, model): notes persist across its turns
                turns = []
                for q in sc["turns"]:
                    t = time.perf_counter()
                    res = ask(server, backends[k], q, max_steps=SETTINGS["max_steps"],
                              direct_fallback=(k == "v2"))
                    turns.append({"query": q, "seconds": round(time.perf_counter() - t, 2),
                                  "answer": res.answer, "stop_reason": res.stop_reason, "declined": res.declined,
                                  "tool_steps": [asdict(s) for s in res.tool_steps],
                                  "raw_outputs": res.raw_outputs})
                    print(f"[{sc['id']}] {k}: {len(res.tool_steps)} call(s), {res.stop_reason}", flush=True)
                runs[k] = turns
            out_scen.append({**sc, "runs": runs})
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=30)

    manifests = {k: json.loads((GGUF_DIR / m[2]).read_text(encoding="utf-8")) for k, m in MODELS.items()}
    meta = {
        "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": _git(),
        "models": {k: {"label": m[0], "file": m[1], "sha256": manifests[k]["files"][m[1]]["sha256"],
                       "source": manifests[k].get("source_note")} for k, m in MODELS.items()},
        "runtime": {"llama_cpp": a.llama_build, "threads": a.threads, "machine": "laptop CPU (recording machine)"},
        "settings": SETTINGS,
        "python": sys.version.split()[0],
    }
    data = {"meta": meta, "tools": _tools(), "scenarios": out_scen}
    Path(a.out).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
