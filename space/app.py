"""Side-by-side demo: base Qwen3-1.7B vs the LoRA fine-tune, both driving our own MCP server.

Each model runs in its own llama-server (GGUF, CPU). For every question, each model gets its own
per-session MCP server (`tle-demo-tools`), lists its tools over MCP, decides which to call, and
answers from the results. Nothing here is a benchmark: the measured results are in the repo.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict

import anyio
import gradio as gr
from mcp import Client

from tle.mcp_demo.agent import AgentResult, ask
from tle.mcp_demo.backends import OpenAICompletionsBackend
from tle.mcp_demo.server import build_server

REPO_URL = os.environ.get("REPO_URL", "https://github.com/ishankhurana27/Toolcalling-Qlora-eval")
MODELS = {
    "base": ("Qwen3-1.7B (base)", os.environ.get("BASE_URL", "http://127.0.0.1:8082/v1")),
    "v2": ("Qwen3-1.7B + LoRA v2 (fine-tuned)", os.environ.get("V2_URL", "http://127.0.0.1:8081/v1")),
}
BACKENDS = {k: OpenAICompletionsBackend(url, "local", max_tokens=384, timeout=180) for k, (_, url) in MODELS.items()}
MAX_SESSIONS = 200
EXAMPLES = [
    "How many pounds is 5 kg?",
    "What is 17.5% of 2400?",
    "Convert 98.6 F to celsius and also tell me 2^16.",
    "What time is it in Tokyo right now?",
    "How many days are there from 2026-12-15 to 2027-03-01?",
    "Save a note titled 'Groceries' that says milk, eggs and bread.",
    "What notes do I have?",
    "Who wrote the novel Pride and Prejudice?",
    "Write a two-line poem about rain.",
]

# One MCP server per (browser session, model): notes never leak between visitors or between models.
_servers: OrderedDict[tuple[str, str], object] = OrderedDict()


def _server(session: str, model: str):
    key = (session, model)
    if key not in _servers:
        _servers[key] = build_server()
        while len(_servers) > MAX_SESSIONS:
            _servers.popitem(last=False)
    _servers.move_to_end(key)
    return _servers[key]


def _tools_markdown() -> str:
    async def go():
        async with Client(build_server()) as c:
            return (await c.list_tools()).tools
    tools = anyio.run(go)
    rows = "\n".join(f"| `{t.name}` | {t.description} |" for t in tools)
    return f"| Tool | What it does |\n| --- | --- |\n{rows}"


def _render(res: AgentResult | None, seconds: float | None, error: str | None = None) -> str:
    if error:
        return f"⚠️ {error}"
    if res is None:
        return "_thinking…_"
    out = []
    if res.tool_steps:
        out.append("**Tool calls (over MCP)**")
        for i, s in enumerate(res.tool_steps, 1):
            args = json.dumps(s.arguments, ensure_ascii=False)
            mark = "❌" if s.is_error else "→"
            out.append(f"{i}. `{s.name}({args})`  \n   {mark} `{s.result[:300]}`")
    else:
        out.append("**No tool called**")
    if res.declined:
        out.append(f"> Declined with tools: _{res.declined}_  \n> Asked again without tools (direct-answer fallback).")
    labels = {"answer": "", "max_steps": "stopped: step limit", "repeated_call": "stopped: repeated the same call",
              "invalid_tool_call": "stopped: malformed tool call"}
    answer = res.answer if res.answer is not None else "_(no final answer)_"
    out.append(f"**Answer**\n\n{answer}")
    note = labels[res.stop_reason]
    out.append(f"<sub>{seconds:.1f}s{' · ' + note if note else ''}</sub>")
    return "\n\n".join(out)


def run(query: str, fallback: bool, request: gr.Request):
    query = (query or "").strip()[:500]
    if not query:
        yield "", ""
        return
    session = getattr(request, "session_hash", None) or "anon"
    outputs = {"base": _render(None, None), "v2": _render(None, None)}
    yield outputs["base"], outputs["v2"]
    for key in ("v2", "base"):
        t = time.time()
        try:
            res = ask(_server(session, key), BACKENDS[key], query, max_steps=5,
                      direct_fallback=fallback and key == "v2")
            outputs[key] = _render(res, time.time() - t)
        except Exception as e:  # keep the other column alive
            outputs[key] = _render(None, None, f"{type(e).__name__}: {e}")
        yield outputs["base"], outputs["v2"]


with gr.Blocks(title="Tool-calling LoRA + MCP demo") as demo:
    gr.Markdown(
        "# A 1.7B model that drives real MCP tools\n"
        "Base **Qwen3-1.7B** vs the same model after a **QLoRA fine-tune for function calling**. Both connect "
        "to our own MCP server, read its tools, decide which to call (or none), call them over MCP and answer.\n\n"
        f"Benchmark results (BFCL, with CIs and significance tests) and all code: [{REPO_URL}]({REPO_URL}). "
        "This page runs 4-bit GGUF copies on a free 2-vCPU machine, so expect a few seconds per answer."
    )
    with gr.Row():
        q = gr.Textbox(label="Ask something", placeholder="e.g. How many pounds is 5 kg?", scale=5)
        go = gr.Button("Run both", variant="primary", scale=1)
    fb = gr.Checkbox(value=True, label="Direct-answer fallback for the fine-tuned model",
                     info="Fine-tuning taught it to reply 'None of the available tools can do this' whenever no tool "
                          "fits. With this on, it is asked again without tools so plain questions still get answered.")
    gr.Examples(EXAMPLES, inputs=q)
    with gr.Row():
        with gr.Column():
            gr.Markdown(f"### {MODELS['base'][0]}")
            out_base = gr.Markdown()
        with gr.Column():
            gr.Markdown(f"### {MODELS['v2'][0]}")
            out_v2 = gr.Markdown()
    with gr.Accordion("Tools on our MCP server (tle-demo-tools)", open=False):
        gr.Markdown(_tools_markdown())
        gr.Markdown("Offline and deterministic: no network, no API keys, no file access. Notes live only in your "
                    "browser session.")
    go.click(run, [q, fb], [out_base, out_v2])
    q.submit(run, [q, fb], [out_base, out_v2])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=20).launch(
        server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", "7860")))
