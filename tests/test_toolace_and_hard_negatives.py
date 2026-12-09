import json
import random
from collections import Counter

from tle.data.build_sft import build_hard_negatives, slice_targets
from tle.data.chat_format import EMPTY_THINK, render_training_text
from tle.data.normalize import (
    TOOLACE_TOOLS_MARKER,
    expand_steps,
    normalize_toolace_row,
    normalize_xlam_row,
    parse_toolace_calls,
    safe_tool_name,
)

TOOLS = [
    {"name": "Market Trends API", "description": "Market trends.",
     "parameters": {"type": "dict", "properties": {"country": {"type": "string"}, "n": {"type": "number"}},
                    "required": ["country"]}},
    {"name": "civilRights.getLeaders", "description": "Leaders of a movement.",
     "parameters": {"type": "dict", "properties": {"movement": {"type": "string"}}, "required": ["movement"]}},
]


def _raw(conv):
    system = "You are an expert.\n" + TOOLACE_TOOLS_MARKER + json.dumps(TOOLS) + ".\nNO other text."
    return {"system": system, "conversations": [{"from": f, "value": v} for f, v in conv]}


def test_safe_tool_name():
    assert safe_tool_name("Market Trends API") == "Market_Trends_API"
    assert safe_tool_name("civilRights.getLeaders") == "civilRights_getLeaders"
    assert safe_tool_name("3d render") == "f_3d_render"


def test_parse_toolace_calls():
    m = {"Market Trends API": "Market_Trends_API", "civilRights.getLeaders": "civilRights_getLeaders"}
    calls = parse_toolace_calls('[Market Trends API(country="us", n=3), civilRights.getLeaders(movement="X")]', m)
    assert calls == [{"name": "Market_Trends_API", "arguments": {"country": "us", "n": 3}},
                     {"name": "civilRights_getLeaders", "arguments": {"movement": "X"}}]
    assert parse_toolace_calls("Sure, here is the answer.", m) is None
    assert parse_toolace_calls('[Market Trends API("us")]', m) is None  # positional args rejected
    assert parse_toolace_calls("[Market Trends API(country=get())]", m) is None  # non-literal


def test_toolace_conversation_and_steps():
    st = Counter()
    row = normalize_toolace_row(_raw([
        ("user", "Top trends in the US?"),
        ("assistant", '[Market Trends API(country="us")]'),
        ("tool", '[{"name": "Market Trends API", "results": {"x": 1}}]'),
        ("assistant", "The S&P 500 is up."),
    ]), 7, st)
    assert st["toolace_ok"] == 1 and row["slice"] == "toolace_multi"
    assert row["id"] == "toolace-7" and row["meta"]["has_tool_results"]
    assert [t["function"]["name"] for t in row["tools"]] == ["Market_Trends_API", "civilRights_getLeaders"]
    assert row["tools"][0]["function"]["parameters"]["properties"]["n"]["type"] == "float"
    assert all(m["role"] != "system" for m in row["messages"])

    steps = expand_steps(row)
    assert [len(s["messages"]) for s in steps] == [2, 4]
    assert steps[0]["messages"][-1]["tool_calls"][0]["function"]["name"] == "Market_Trends_API"
    assert steps[1]["messages"][-1]["content"] == "The S&P 500 is up."
    # Loss covers only the last assistant turn: it alone carries the empty think block.
    marker = "<|im_start|>assistant\n" + EMPTY_THINK
    for s in steps:
        text = render_training_text(s, no_think=True)
        assert text.count(marker) == 1
        assert text.endswith("<|im_end|>\n")
    assert "<tool_response>" in render_training_text(steps[1], no_think=True)


def test_toolace_rejects():
    st = Counter()
    assert normalize_toolace_row(_raw([("user", "q"), ("assistant", '[unknown_tool(a=1)]')]), 0, st) is None
    assert normalize_toolace_row(_raw([("user", "q"), ("assistant", '[Market Trends API(zzz=1)]')]), 1, st) is None
    assert normalize_toolace_row({"system": "no tools here", "conversations": []}, 2, st) is None
    single = normalize_toolace_row(_raw([("user", "q"), ("assistant", "I need the country.")]), 3, st)
    assert single["slice"] == "toolace_single" and single["meta"]["n_calls"] == 0
    assert st["toolace_reject_call_not_in_tools"] == 1 and st["toolace_reject_arg_not_in_schema"] == 1
    assert st["toolace_reject_other_prompt_format"] == 1


def _xlam(i, tools, answers, query):
    return normalize_xlam_row({"id": i, "query": query, "tools": json.dumps(tools),
                               "answers": json.dumps(answers)}, Counter())


def test_hard_negatives_remove_called_tools_and_skip_variants():
    cfg = {"max_name_ratio": 70, "max_desc_token_set_ratio": 80,
           "reply_templates": ["None of the available tools can do this. x"]}
    p = {"q": {"type": "str", "description": "query"}}
    ok = _xlam(1, [{"name": "factorial", "description": "Factorial of n.", "parameters": p},
                   {"name": "reverse_string", "description": "Reverse a string.", "parameters": p}],
               [{"name": "factorial", "arguments": {"q": "7"}}], "Factorial of 7?")
    variant = _xlam(2, [{"name": "get_weather", "description": "Weather for a city.", "parameters": p},
                        {"name": "get_weather_v2", "description": "Weather for a city.", "parameters": p}],
                    [{"name": "get_weather", "arguments": {"q": "Oslo"}}], "Weather in Oslo?")
    alone = _xlam(3, [{"name": "factorial", "description": "Factorial of n.", "parameters": p}],
                  [{"name": "factorial", "arguments": {"q": "5"}}], "Factorial of 5?")
    st = Counter()
    out = build_hard_negatives([ok, variant, alone], 5, cfg, random.Random(0), st)
    assert len(out) == 1
    assert [t["function"]["name"] for t in out[0]["tools"]] == ["reverse_string"]
    assert out[0]["slice"] == "hard_negatives" and "tool_calls" not in out[0]["messages"][1]
    assert out[0]["messages"][0]["content"] == "Factorial of 7?"
    assert st["hardneg_skipped_similar_tool"] == 1 and st["hardneg_skipped_no_other_tools"] == 1


def test_slice_targets_v2():
    cfg = {"mix": {"xlam_calls": 10, "negatives": 2, "hard_negatives": 3, "toolace_single": 4,
                   "toolace_multi": 5, "multi_turn": 9},
           "sources": {"apigen_mt": {"enabled": False}, "toolace": {"enabled": True}}}
    assert slice_targets(cfg) == {"calls": 10, "negatives": 2, "hard_negatives": 3,
                                  "toolace_single": 4, "toolace_multi": 5}
    cfg["sources"]["toolace"]["enabled"] = False
    cfg["mix"]["hard_negatives"] = 0
    assert slice_targets(cfg) == {"calls": 10, "negatives": 2}
