"""MCP transfer test: run configs/mcp_transfer/tasks.yaml through base and tuned_v2 (Q4_K_M GGUF,
llama.cpp, CPU), grade every task, and write runs/<date>_mcp_transfer_<sha>/.

    python scripts/run_mcp_transfer.py              # starts two llama-servers, runs, stops them
    python scripts/run_mcp_transfer.py --limit 5    # smoke test (written with status "smoke")

Each condition is a model with or without the system prompt from configs/data.yaml
(`<model>+sys`, DECISIONS.md 42). Settings match the demo, except the direct-answer fallback is
OFF: this measures the models' own behaviour. Results reach the README only through
`python -m tle report`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from tle.mcp_demo.agent import default_system_prompt
from tle.mcp_demo.backends import OpenAICompletionsBackend
from tle.mcp_demo.local_llama import llama_servers
from tle.mcp_demo.transfer import load_tasks, run_case, summarize
from tle.runinfo import base_run_record, make_run_id, unique_run_dir, write_json

ROOT = Path(__file__).resolve().parents[1]
GGUF_DIR = ROOT / "artifacts" / "gguf" / "gguf"
MODELS = {  # label: (gguf, manifest, port)
    "base": ("qwen3-1.7b-base-Q4_K_M.gguf", "qwen3-1.7b-base.manifest.json", 8082),
    "tuned_v2": ("qwen3-1.7b-tle-v2-Q4_K_M.gguf", "qwen3-1.7b-tle-v2.manifest.json", 8081),
}
# condition label: (model, with system prompt). The first one is the McNemar reference.
CONDITIONS = {"base": ("base", False), "tuned_v2": ("tuned_v2", False),
              "base+sys": ("base", True), "tuned_v2+sys": ("tuned_v2", True)}
SETTINGS = {"temperature": 0, "max_tokens": 384, "max_steps": 5, "context": 4096, "direct_fallback": False,
            "quant": "Q4_K_M", "chat_history_between_turns": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=str(ROOT / "configs" / "mcp_transfer" / "tasks.yaml"))
    ap.add_argument("--llama-server", default=str(ROOT / "build" / "llama-cpp-win-b13304" / "llama-server.exe"))
    ap.add_argument("--llama-build", default="b13304")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    a = ap.parse_args()
    conditions = {k: CONDITIONS[k] for k in a.conditions}
    models = {m: MODELS[m] for m in dict.fromkeys(m for m, _ in conditions.values())}
    system_prompt = default_system_prompt()

    tasks_path = Path(a.tasks)
    now, tasks = load_tasks(tasks_path)
    if a.limit:
        tasks = tasks[: a.limit]
    run_id, run_dir = unique_run_dir(make_run_id("mcp_transfer", "smoke" if a.limit else None))
    manifests = {k: json.loads((GGUF_DIR / m[1]).read_text(encoding="utf-8")) for k, m in models.items()}
    rec = base_run_record(
        run_id, "mcp_transfer", status="running",
        tasks_file=str(tasks_path.relative_to(ROOT)).replace("\\", "/"),
        tasks_sha256=hashlib.sha256(tasks_path.read_bytes()).hexdigest(), n_tasks=len(tasks),
        fixed_now=now.isoformat(), settings=SETTINGS,
        conditions={k: {"model": m, "system_prompt": sp} for k, (m, sp) in conditions.items()},
        system_prompt={"text": system_prompt, "sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
                       "source": "configs/data.yaml system_prompt.text"},
        models={k: {"file": m[0], "sha256": manifests[k]["files"][m[0]]["sha256"],
                    "source": manifests[k].get("source_note")} for k, m in models.items()},
        runtime={"llama_cpp": a.llama_build, "threads": a.threads, "device": "CPU"})
    write_json(run_dir / "run.json", rec)

    cases = []
    specs = {k: (GGUF_DIR / m[0], m[2]) for k, m in models.items()}
    with llama_servers(a.llama_server, specs, threads=a.threads, ctx=SETTINGS["context"],
                       log_dir=run_dir / "logs", start=not a.no_start) as urls:
        backends = {k: OpenAICompletionsBackend(u, "local", max_tokens=SETTINGS["max_tokens"], timeout=300)
                    for k, u in urls.items()}
        with open(run_dir / "cases.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for i, task in enumerate(tasks, 1):
                for k, (m, with_sp) in conditions.items():
                    t0 = time.perf_counter()
                    case = run_case(task, backends[m], now, max_steps=SETTINGS["max_steps"],
                                    system_prompt=system_prompt if with_sp else None)
                    case = {"model": k, **case, "seconds": round(time.perf_counter() - t0, 2)}
                    cases.append(case)
                    f.write(json.dumps(case, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"[{i}/{len(tasks)}] {task.id} {k}: {'PASS' if case['passed'] else 'fail'} "
                          f"({case['n_calls']} call(s), {case['stop_reason']}, {case['seconds']}s)", flush=True)

    summary = summarize(cases)
    write_json(run_dir / "summary.json", summary)
    rec.update(status="smoke" if a.limit else "done")
    write_json(run_dir / "run.json", rec)
    for m, s in summary["per_model"].items():
        print(f"{m}: {s['overall']['passed']}/{s['overall']['n']}")
    print(run_dir)


if __name__ == "__main__":
    main()
