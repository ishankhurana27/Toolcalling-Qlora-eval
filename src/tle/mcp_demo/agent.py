"""MCP client loop: the model picks tools from any MCP server and calls them over MCP.

The prompt is the exact format the model was trained and evaluated on (BFCL's QwenFC format with
thinking off, `tle.data.chat_format.render_prompt(..., no_think=True)`). MCP tool schemas are JSON
Schema, so they go through the same conversion as the training data (`convert_tool`: object ->
dict, number -> float, plus BFCL's Python hint). Tool results go back as `tool` messages, which
render as `<tool_response>` blocks, as in BFCL multi-turn.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio
from mcp import Client

from tle.data.chat_format import assistant_tool_call_message, render_prompt
from tle.data.normalize import convert_tool
from tle.mcp_demo.backends import Backend

_KEEP_KEYS = {"type", "description", "properties", "required", "items", "enum", "default"}
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

StopReason = Literal["answer", "max_steps", "repeated_call", "invalid_tool_call"]

# Every no-call reply in the training data starts with this (configs/data.yaml negatives.reply_templates).
# Fine-tuning made it the model's reply to *any* request no tool fits, including plain questions.
DECLINE_PREFIX = "None of the available tools can do this."


def default_system_prompt() -> str:
    """The system prompt from configs/data.yaml (`system_prompt.text`), the one v3 trained with."""
    from tle.config import load_config
    return load_config("data")["system_prompt"]["text"]


# ---------------- MCP tool schema -> training/eval tool format ----------------

def clean_schema(schema: Any) -> Any:
    """Keep only the JSON-schema keys BFCL-style tools use; drop titles and other noise.

    `anyOf: [X, {"type": "null"}]` (how Optional[X] is often written) becomes X.
    """
    if not isinstance(schema, dict):
        return schema
    s = dict(schema)
    if isinstance(s.get("anyOf"), list):
        non_null = [b for b in s["anyOf"] if not (isinstance(b, dict) and b.get("type") == "null")]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            s = {**non_null[0], **{k: v for k, v in s.items() if k != "anyOf"}}
    if isinstance(s.get("type"), list):
        types = [t for t in s["type"] if t != "null"]
        s["type"] = types[0] if types else "string"
    out = {k: v for k, v in s.items() if k in _KEEP_KEYS}
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: clean_schema(v) for k, v in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = clean_schema(out["items"])
    return out


def mcp_tool_to_prompt_tool(tool: Any) -> dict[str, Any]:
    """An MCP `Tool` -> the OpenAI-wrapped BFCL-style dict that `render_prompt` expects."""
    params = clean_schema(tool.input_schema or {})
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return convert_tool({"name": tool.name, "description": tool.description or "", "parameters": params})


# ---------------- model output parsing ----------------

@dataclass
class ParsedOutput:
    calls: list[dict[str, Any]]
    text: str
    errors: list[str]


def parse_model_output(raw: str) -> ParsedOutput:
    """`<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks plus any remaining text."""
    calls, errors = [], []
    for m in _TOOL_CALL.finditer(raw):
        try:
            obj = json.loads(m.group(1))
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            if not isinstance(name, str) or not isinstance(args, dict):
                raise TypeError("name must be a string and arguments an object")
            calls.append({"name": name, "arguments": args})
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            errors.append(f"{type(e).__name__}: {m.group(1)[:200]}")
    text = _TOOL_CALL.sub("", _THINK.sub("", raw)).strip()
    return ParsedOutput(calls, text, errors)


# ---------------- agent loop ----------------

@dataclass
class ToolStep:
    name: str
    arguments: dict[str, Any]
    result: str
    is_error: bool


@dataclass
class AgentResult:
    answer: str | None
    stop_reason: StopReason
    tool_steps: list[ToolStep] = field(default_factory=list)
    raw_outputs: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)  # pass back as `history` to continue
    declined: str | None = None  # the model's "no tool fits" reply, when direct_fallback replaced it


def _result_text(result: Any) -> str:
    if result.structured_content is not None and not result.is_error:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return "\n".join(getattr(c, "text", "") for c in result.content).strip()


async def list_prompt_tools(client: Client) -> tuple[list[dict[str, Any]], set[str]]:
    tools, cursor = [], None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if not cursor:
            break
    return [mcp_tool_to_prompt_tool(t) for t in tools], {t.name for t in tools}


async def run_agent(client: Client, backend: Backend, query: str, *, max_steps: int = 6,
                    history: list[dict[str, Any]] | None = None, direct_fallback: bool = False,
                    system_prompt: str | None = None) -> AgentResult:
    """Answer `query` using the tools of the connected MCP server. One step = one model turn.

    direct_fallback: when the model declines because no tool fits (DECLINE_PREFIX), ask it once
    more with no tools in the prompt, so a plain question still gets an answer. The decline is
    kept in `AgentResult.declined`. Off by default, so the loop shows the model's real behaviour.
    system_prompt: sent as the first message (before the tool list), unless `history` already
    starts with a system message. v3 saw this layout in half its training rows; see
    `default_system_prompt()`.
    """
    tools, names = await list_prompt_tools(client)
    history = list(history or [])
    if system_prompt and not (history and history[0]["role"] == "system"):
        history.insert(0, {"role": "system", "content": system_prompt})
    messages = [*history, {"role": "user", "content": query}]
    res = AgentResult(answer=None, stop_reason="max_steps", messages=messages)
    prev_calls: list[dict[str, Any]] | None = None

    for _ in range(max_steps):
        prompt = render_prompt(messages, tools, no_think=True)
        raw = await anyio.to_thread.run_sync(backend.generate, prompt)
        res.raw_outputs.append(raw)
        parsed = parse_model_output(raw)

        if not parsed.calls:
            res.answer = parsed.text if not parsed.errors else raw.strip()
            res.stop_reason = "invalid_tool_call" if parsed.errors else "answer"
            if direct_fallback and not parsed.errors and res.answer.startswith(DECLINE_PREFIX):
                res.declined = res.answer
                plain = await anyio.to_thread.run_sync(
                    backend.generate, render_prompt(messages, [], no_think=True))
                res.raw_outputs.append(plain)
                res.answer = parse_model_output(plain).text
            messages.append({"role": "assistant", "content": res.answer})
            return res
        if parsed.calls == prev_calls:  # the v1 failure mode: same call again instead of answering
            res.stop_reason = "repeated_call"
            return res
        prev_calls = parsed.calls

        msg = assistant_tool_call_message(parsed.calls)
        msg["content"] = parsed.text
        messages.append(msg)
        for call in parsed.calls:
            if call["name"] not in names:
                text, is_error = f"Error: there is no tool named {call['name']!r}.", True
            else:
                result = await client.call_tool(call["name"], call["arguments"])
                text, is_error = _result_text(result), bool(result.is_error)
            res.tool_steps.append(ToolStep(call["name"], call["arguments"], text, is_error))
            messages.append({"role": "tool", "content": text})
    return res


def ask(server: Any, backend: Backend, query: str, **kw: Any) -> AgentResult:
    """Sync helper: connect to `server` (an MCPServer, StdioServerParameters or URL), run one query."""
    async def _go() -> AgentResult:
        async with Client(server) as client:
            return await run_agent(client, backend, query, **kw)
    return anyio.run(_go)
