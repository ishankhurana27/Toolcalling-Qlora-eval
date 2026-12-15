"""MCP demo: the server's tools, the schema conversion, output parsing and the agent loop.

No model is needed: ScriptedBackend plays the model. Everything goes through a real MCP client
(in-process, plus one stdio test that launches the server as a subprocess).
"""

from __future__ import annotations

import datetime as dt
import json
import sys

import anyio
import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from tle.data.chat_format import PY_HINT, render_prompt  # noqa: E402
from tle.mcp_demo.agent import (  # noqa: E402
    ask,
    clean_schema,
    list_prompt_tools,
    mcp_tool_to_prompt_tool,
    parse_model_output,
)
from tle.mcp_demo.backends import ScriptedBackend  # noqa: E402
from tle.mcp_demo.server import MAX_NOTES, build_server, convert, safe_eval  # noqa: E402

FIXED_NOW = dt.datetime(2026, 12, 15, 6, 30, tzinfo=dt.timezone.utc)


def call(name: str, args: dict) -> str:
    return f'<tool_call>\n{{"name": "{name}", "arguments": {json.dumps(args)}}}\n</tool_call>'


def call_tool(server, name, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


# ---------------- pure helpers ----------------

@pytest.mark.parametrize("expr,expected", [
    ("2 + 3 * 4", 14), ("2^10", 1024), ("(12.5 * 4) / 3", 50 / 3), ("sqrt(16) + abs(-2)", 6.0),
    ("-3 // 2", -2), ("max(1, 7, 3)", 7), ("round(pi, 2)", 3.14),
])
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "().__class__", "open('x')", "a + 1", "lambda: 1",
    "9 ** 9 ** 9", "10 ** 1000", "1 / 0", "x" * 201, "'a' * 3", "True + 1",
])
def test_safe_eval_rejects(expr):
    with pytest.raises(ValueError):
        safe_eval(expr)


@pytest.mark.parametrize("v,a,b,expected", [
    (10, "km", "mi", 6.213712), (100, "C", "F", 212.0), (32, "fahrenheit", "celsius", 0.0),
    (1, "lb", "g", 453.59237), (60, "mph", "km/h", 96.56064), (2, "cups", "ml", 473.176473),
])
def test_convert(v, a, b, expected):
    assert convert(v, a, b) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("a,b", [("km", "kg"), ("C", "km"), ("parsec", "km")])
def test_convert_rejects(a, b):
    with pytest.raises(ValueError):
        convert(1, a, b)


# ---------------- server over MCP ----------------

def test_tool_results_and_errors_over_mcp():
    srv = build_server(now=lambda: FIXED_NOW)
    r = call_tool(srv, "calculate", {"expression": "2^10 + sqrt(16)"})
    assert not r.is_error and r.structured_content["result"] == 1028.0
    r = call_tool(srv, "current_time", {"timezone": "Asia/Kolkata"})
    assert r.structured_content["datetime"] == "2026-12-15T12:00:00+05:30"
    assert r.structured_content["weekday"] == "Tuesday"
    r = call_tool(srv, "days_between", {"start_date": "2026-12-15", "end_date": "2027-01-01"})
    assert r.structured_content["days"] == 17
    # deliberate errors reach the model with their message, not a generic crash
    for name, args, needle in [("calculate", {"expression": "1/0"}, "division by zero"),
                               ("calculate", {"expression": "sqrt(-1)"}, "math domain error"),
                               ("convert_units", {"value": 1, "from_unit": "km", "to_unit": "kg"}, "cannot convert"),
                               ("current_time", {"timezone": "Mars/Base"}, "unknown time zone"),
                               ("days_between", {"start_date": "15/12/2026", "end_date": "2027-01-01"}, "YYYY-MM-DD")]:
        r = call_tool(srv, name, args)
        assert r.is_error and needle in r.content[0].text, (name, r.content[0].text)


def test_notes_are_per_server_and_capped():
    a, b = build_server(), build_server()

    async def go():
        async with Client(a) as ca, Client(b) as cb:
            await ca.call_tool("add_note", {"title": "Groceries", "text": "milk, eggs"})
            await ca.call_tool("add_note", {"title": "Trip", "text": "book train to Jaipur"})
            found = await ca.call_tool("search_notes", {"query": "jaipur"})
            other = await cb.call_tool("list_notes", {})
            for i in range(MAX_NOTES - 2):
                await ca.call_tool("add_note", {"title": f"n{i}", "text": "x"})
            full = await ca.call_tool("add_note", {"title": "one too many", "text": "x"})
            return found, other, full
    found, other, full = anyio.run(go)
    assert [n["title"] for n in found.structured_content["matches"]] == ["Trip"]
    assert other.structured_content["notes"] == []
    assert full.is_error and "full" in full.content[0].text


# ---------------- schema conversion ----------------

def test_mcp_tools_render_in_training_format():
    async def go():
        async with Client(build_server()) as c:
            return await list_prompt_tools(c)
    tools, names = anyio.run(go)
    assert names == {"calculate", "convert_units", "current_time", "days_between",
                     "add_note", "list_notes", "search_notes"}
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    cu = by_name["convert_units"]
    assert cu["description"].endswith(PY_HINT)
    assert cu["parameters"]["type"] == "dict"
    assert cu["parameters"]["required"] == ["value", "from_unit", "to_unit"]
    assert cu["parameters"]["properties"]["value"]["type"] == "float"
    assert '"title": "' not in json.dumps(tools)  # schema titles dropped (add_note has a *param* "title")
    assert by_name["list_notes"]["parameters"] == {"type": "dict", "properties": {}, "required": []}
    prompt = render_prompt([{"role": "user", "content": "hi"}], tools, no_think=True)
    assert prompt.count('{"name": "') == 7 and prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_clean_schema_optional_and_type_lists():
    s = {"type": "object", "title": "X", "additionalProperties": False, "properties": {
        "a": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None, "description": "d"},
        "b": {"type": ["string", "null"], "title": "B"},
        "c": {"type": "array", "items": {"type": "object", "title": "I", "properties": {}}}}}
    out = clean_schema(s)
    assert out["properties"]["a"] == {"type": "integer", "default": None, "description": "d"}
    assert out["properties"]["b"] == {"type": "string"}
    assert out["properties"]["c"]["items"] == {"type": "object", "properties": {}}

    class T:  # minimal stand-in for mcp_types.Tool
        name, description, input_schema = "f", None, None
    assert mcp_tool_to_prompt_tool(T())["function"]["parameters"] == {"type": "dict", "properties": {}, "required": []}


# ---------------- output parsing ----------------

def test_parse_model_output():
    p = parse_model_output(call("calculate", {"expression": "1+1"}) + "\n" + call("list_notes", {}))
    assert [c["name"] for c in p.calls] == ["calculate", "list_notes"] and p.text == "" and not p.errors
    p = parse_model_output('<tool_call>\n{"name": "f", "arguments": "{\\"x\\": 1}"}\n</tool_call>')
    assert p.calls == [{"name": "f", "arguments": {"x": 1}}]
    p = parse_model_output("<think>\nhmm\n</think>\n\nNo tool needed: 4.")
    assert p.calls == [] and p.text == "No tool needed: 4."
    p = parse_model_output('<tool_call>\n{"name": "f", "arguments": {broken}\n</tool_call>')
    assert p.calls == [] and len(p.errors) == 1


# ---------------- agent loop ----------------

def test_agent_calls_tool_then_answers():
    be = ScriptedBackend([call("convert_units", {"value": 10, "from_unit": "km", "to_unit": "mi"}),
                          "10 km is about 6.21 miles."])
    res = ask(build_server(), be, "How many miles is 10 km?")
    assert res.stop_reason == "answer" and res.answer == "10 km is about 6.21 miles."
    assert [(s.name, s.is_error) for s in res.tool_steps] == [("convert_units", False)]
    assert json.loads(res.tool_steps[0].result)["result"] == 6.213712
    # second prompt = training format with the tool result as a <tool_response> user turn
    assert "<|im_start|>user\n<tool_response>\n{" in be.prompts[1]
    assert be.prompts[1] == render_prompt(res.messages[:-1], _tools(), no_think=True)


def test_agent_no_call_answers_directly():
    res = ask(build_server(), ScriptedBackend(["Paris is the capital of France."]), "Capital of France?")
    assert res.stop_reason == "answer" and res.tool_steps == []


def test_agent_parallel_calls_and_unknown_tool():
    be = ScriptedBackend([call("calculate", {"expression": "2*21"}) + "\n" + call("get_weather", {"city": "Pune"}),
                          "42, and I have no weather tool."])
    res = ask(build_server(), be, "2*21, and weather in Pune?")
    assert [(s.name, s.is_error) for s in res.tool_steps] == [("calculate", False), ("get_weather", True)]
    assert "no tool named 'get_weather'" in res.tool_steps[1].result
    assert be.prompts[1].count("<tool_response>") == 2


def test_agent_stops_on_repeated_call_and_max_steps():
    c = call("list_notes", {})
    res = ask(build_server(), ScriptedBackend([c, c]), "show notes")
    assert res.stop_reason == "repeated_call" and len(res.tool_steps) == 1
    outs = [call("calculate", {"expression": f"{i}+1"}) for i in range(3)]
    res = ask(build_server(), ScriptedBackend(outs), "count", max_steps=3)
    assert res.stop_reason == "max_steps" and res.answer is None and len(res.tool_steps) == 3


def test_agent_invalid_tool_call_is_reported():
    res = ask(build_server(), ScriptedBackend(['<tool_call>\n{"name": calculate}\n</tool_call>']), "x")
    assert res.stop_reason == "invalid_tool_call" and res.tool_steps == []


def test_stdio_server_subprocess():
    """The server works as a real stdio MCP server (what Claude Desktop / Cursor would launch)."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "tle.mcp_demo.server"])
    be = ScriptedBackend([call("days_between", {"start_date": "2026-01-01", "end_date": "2026-12-25"}),
                          "358 days."])
    res = ask(params, be, "Days from Jan 1 to Christmas 2026?")
    assert res.stop_reason == "answer" and json.loads(res.tool_steps[0].result)["days"] == 358


def _tools():
    async def go():
        async with Client(build_server()) as c:
            return (await list_prompt_tools(c))[0]
    return anyio.run(go)


def test_direct_fallback_on_decline():
    from tle.config import load_config
    from tle.mcp_demo.agent import DECLINE_PREFIX

    assert all(t.startswith(DECLINE_PREFIX) for t in load_config("data")["negatives"]["reply_templates"])
    decline = DECLINE_PREFIX + " The provided functions don't cover this request."
    res = ask(build_server(), ScriptedBackend([decline]), "Capital of Australia?")
    assert res.answer == decline and res.declined is None  # default: the model's real behaviour
    be = ScriptedBackend([decline, "Canberra."])
    res = ask(build_server(), be, "Capital of Australia?", direct_fallback=True)
    assert res.answer == "Canberra." and res.declined == decline and res.stop_reason == "answer"
    assert "<tools>" in be.prompts[0] and "<tools>" not in be.prompts[1]
    assert be.prompts[1].endswith("Capital of Australia?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
