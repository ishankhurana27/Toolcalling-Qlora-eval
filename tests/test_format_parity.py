"""Training prompts must match what BFCL's handler sends at eval time (SPEC "Training data").

Compared against the installed bfcl_eval QwenFCHandler for `Qwen/Qwen3-4B-Instruct-2507-FC`:
  1. real BFCL test cases: our render_prompt == handler._format_prompt, byte for byte
  2. a multi-step history built with the handler's own methods: same equality
  3. training rows: the training text starts with exactly the BFCL prompt; the target's
     tool-call syntax is parsed back by the handler into the expected calls
  4. the tool block has the same structure (keys, "dict" params, Python hint)
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from tle import bfcl as B
from tle.bfcl_plugin import NOTHINK_SUFFIX
from tle.config import model_cfg
from tle.data.chat_format import (
    EMPTY_THINK,
    GEN_PROMPT,
    PY_HINT,
    render_prompt,
    render_training_text,
    unwrap_tool,
)
from tle.data.normalize import normalize_xlam_row

KEY = "Qwen/Qwen3-4B-Instruct-2507-FC"


@pytest.fixture(scope="module")
def handler():
    return B.build_handler(KEY)


def bfcl_prompt(handler, entry):
    """Exactly the single-turn path of BaseHandler.inference_single_turn_prompting."""
    e = copy.deepcopy(entry)
    data = handler._pre_query_processing_prompting(e)
    data = handler.add_first_turn_message_prompting(data, e["question"][0])
    return handler._format_prompt(data["message"], data["function"]), data


@pytest.mark.parametrize("category,index", [
    ("simple_python", 0), ("multiple", 3), ("parallel", 5), ("parallel_multiple", 7),
    ("irrelevance", 2), ("live_simple", 4), ("live_multiple", 11), ("live_irrelevance", 9),
    ("live_relevance", 1),
])
def test_prompt_equals_bfcl_on_real_cases(handler, category, index):
    entry = B.load_entries(category)[index]
    expected, data = bfcl_prompt(handler, entry)
    ours = render_prompt(data["message"], data["function"])
    assert ours == expected
    assert ours.endswith(GEN_PROMPT)


def test_system_message_case_matches(handler):
    entries = [e for e in B.load_entries("live_multiple") if e["question"][0][0]["role"] == "system"]
    if not entries:
        pytest.skip("no system-prompt case in this BFCL version")
    expected, data = bfcl_prompt(handler, entries[0])
    assert render_prompt(data["message"], data["function"]) == expected


def _fake_completion(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(text=text)],
                           usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


def test_multistep_history_matches(handler):
    """History built with the handler's own methods (assistant tool calls + tool responses)."""
    entry = copy.deepcopy(B.load_entries("multi_turn_base")[0])
    data = handler._pre_query_processing_prompting(entry)
    data["function"] = entry["function"]
    data = handler.add_first_turn_message_prompting(data, entry["question"][0])
    reply = ('<tool_call>\n{"name": "cd", "arguments": {"folder": "document"}}\n</tool_call>\n'
             '<tool_call>\n{"name": "mkdir", "arguments": {"dir_name": "temp"}}\n</tool_call>')
    parsed = handler._parse_query_response_prompting(_fake_completion(reply))
    data = handler._add_assistant_message_prompting(data, parsed)
    parsed["model_responses_decoded"] = ["cd(folder='document')", "mkdir(dir_name='temp')"]
    data = handler._add_execution_results_prompting(data, ['{"current_working_directory": "document"}', "None"], parsed)
    data = handler._add_next_turn_user_message_prompting(data, entry["question"][1])
    expected = handler._format_prompt(data["message"], data["function"])
    assert render_prompt(data["message"], data["function"]) == expected
    assert "<tool_response>" in expected


XLAM_ROW = {
    "id": 7,
    "query": "What's the weather in Paris and Tokyo in celsius?",
    "tools": json.dumps([
        {"name": "get_weather", "description": "Current weather for a city.",
         "parameters": {"city": {"description": "City name", "type": "str"},
                        "unit": {"description": "celsius or fahrenheit", "type": "str, optional", "default": "celsius"}}},
        {"name": "get_time", "description": "Local time.", "parameters": {"tz": {"description": "IANA tz", "type": "str"}}},
    ]),
    "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
                           {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}]),
}


def test_training_text_is_bfcl_prompt_plus_target(handler):
    row = normalize_xlam_row(XLAM_ROW, Counter())
    text = render_training_text(row)
    prompt = handler._format_prompt(row["messages"][:-1], [unwrap_tool(t) for t in row["tools"]])
    assert text.startswith(prompt)
    body = text[len(prompt):]
    assert body.endswith("<|im_end|>\n")
    target = body[: -len("<|im_end|>\n")]
    calls = handler._extract_tool_calls(target)
    assert calls == [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
                     {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}]
    assert handler.decode_ast(target, "python", False) == [
        {"get_weather": {"city": "Paris", "unit": "celsius"}}, {"get_weather": {"city": "Tokyo", "unit": "celsius"}}]
    assert "<think>" not in body


def test_negative_target_decodes_to_no_call(handler):
    row = {"messages": [{"role": "user", "content": "Write me a poem."},
                        {"role": "assistant", "content": "None of the available tools can do this."}],
           "tools": normalize_xlam_row(XLAM_ROW, Counter())["tools"]}
    text = render_training_text(row)
    prompt = handler._format_prompt(row["messages"][:-1], [unwrap_tool(t) for t in row["tools"]])
    assert text.startswith(prompt)
    target = text[len(prompt):-len("<|im_end|>\n")]
    assert handler.decode_ast(target, "python", False) == []


def test_every_assistant_turn_prefix_matches(handler):
    """Multi-turn rows: before each assistant turn, the text equals BFCL's prompt for that history."""
    tools = normalize_xlam_row(XLAM_ROW, Counter())["tools"]
    msgs = [
        {"role": "system", "content": "You are a travel agent."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
        {"role": "tool", "content": "{\"temp\": 21}"},
        {"role": "assistant", "content": "It is 21 degrees in Paris."},
        {"role": "user", "content": "And the time there?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_time", "arguments": {"tz": "Europe/Paris"}}}]},
    ]
    text = render_training_text({"messages": msgs, "tools": tools})
    for k, m in enumerate(msgs):
        if m["role"] == "assistant":
            assert text.startswith(handler._format_prompt(msgs[:k], [unwrap_tool(t) for t in tools]))


def test_tool_block_structure_matches_bfcl():
    bfcl_tool = B.load_entries("simple_python")[0]["function"][0]
    ours = unwrap_tool(normalize_xlam_row(XLAM_ROW, Counter())["tools"][0])
    assert list(ours) == list(bfcl_tool) == ["name", "description", "parameters"]
    assert ours["parameters"]["type"] == bfcl_tool["parameters"]["type"] == "dict"
    assert set(ours["parameters"]) == set(bfcl_tool["parameters"])
    assert bfcl_tool["description"].endswith(PY_HINT) and ours["description"].endswith(PY_HINT)


# --- Qwen3-1.7B with thinking disabled (the `base`/`tuned` key since 2026-12-03) -------------

NOTHINK_KEY = "Qwen/Qwen3-1.7B-FC-nothink"
CASES = [("simple_python", 0), ("multiple", 3), ("parallel", 5), ("parallel_multiple", 7),
         ("irrelevance", 2), ("live_simple", 4), ("live_multiple", 11), ("live_irrelevance", 9),
         ("live_relevance", 1)]


@pytest.fixture(scope="module")
def nothink_handler():
    return B.build_handler(NOTHINK_KEY)


def test_configured_models_use_matching_flags():
    base, tuned = model_cfg("base"), model_cfg("tuned")
    assert base["bfcl_key"] == tuned["bfcl_key"] and base["hf_id"] == tuned["hf_id"]
    for m in (base, tuned):
        assert bool(m.get("no_think", False)) == m["bfcl_key"].endswith(NOTHINK_SUFFIX)
        assert m["bfcl_key"] in B.supported_model_keys()
    assert "_" not in NOTHINK_KEY  # BFCL maps result folders back with "_" -> "/"


def test_nothink_key_is_bfcl_17b_fc_plus_empty_think(nothink_handler):
    std = B.build_handler("Qwen/Qwen3-1.7B-FC")
    entry = B.load_entries("simple_python")[0]
    a, _ = bfcl_prompt(std, entry)
    b, _ = bfcl_prompt(nothink_handler, entry)
    assert b == a + EMPTY_THINK
    assert B.model_config(NOTHINK_KEY).model_name == "Qwen/Qwen3-1.7B"


@pytest.mark.parametrize("category,index", CASES)
def test_nothink_prompt_equals_bfcl_on_real_cases(nothink_handler, category, index):
    entry = B.load_entries(category)[index]
    expected, data = bfcl_prompt(nothink_handler, entry)
    assert render_prompt(data["message"], data["function"], no_think=True) == expected
    assert expected.endswith(GEN_PROMPT + EMPTY_THINK)


def test_nothink_multistep_history_matches(nothink_handler):
    entry = copy.deepcopy(B.load_entries("multi_turn_base")[0])
    h = nothink_handler
    data = h._pre_query_processing_prompting(entry)
    data["function"] = entry["function"]
    data = h.add_first_turn_message_prompting(data, entry["question"][0])
    reply = '<tool_call>\n{"name": "cd", "arguments": {"folder": "document"}}\n</tool_call>'
    parsed = h._parse_query_response_prompting(_fake_completion(reply))
    data = h._add_assistant_message_prompting(data, parsed)
    parsed["model_responses_decoded"] = ["cd(folder='document')"]
    data = h._add_execution_results_prompting(data, ['{"current_working_directory": "document"}'], parsed)
    data = h._add_next_turn_user_message_prompting(data, entry["question"][1])
    expected = h._format_prompt(data["message"], data["function"])
    assert render_prompt(data["message"], data["function"], no_think=True) == expected


def test_nothink_training_text_is_bfcl_prompt_plus_target(nothink_handler):
    row = normalize_xlam_row(XLAM_ROW, Counter())
    text = render_training_text(row, no_think=True)
    prompt = nothink_handler._format_prompt(row["messages"][:-1], [unwrap_tool(t) for t in row["tools"]])
    assert prompt.endswith(GEN_PROMPT + EMPTY_THINK)
    assert text.startswith(prompt)
    target = text[len(prompt):-len("<|im_end|>\n")]
    assert target.startswith("<tool_call>") and "<think>" not in target
    assert nothink_handler.decode_ast(target, "python", False) == [
        {"get_weather": {"city": "Paris", "unit": "celsius"}}, {"get_weather": {"city": "Tokyo", "unit": "celsius"}}]


def test_nothink_negative_target(nothink_handler):
    row = {"messages": [{"role": "user", "content": "Write me a poem."},
                        {"role": "assistant", "content": "None of the available tools can do this."}],
           "tools": normalize_xlam_row(XLAM_ROW, Counter())["tools"]}
    text = render_training_text(row, no_think=True)
    prompt = nothink_handler._format_prompt(row["messages"][:-1], [unwrap_tool(t) for t in row["tools"]])
    assert text == prompt + "None of the available tools can do this.<|im_end|>\n"
