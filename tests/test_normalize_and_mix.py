import json
import random
from collections import Counter

from tle.data.build_sft import build_negatives, keywords, stratified_sample, val_split
from tle.data.chat_format import PY_HINT
from tle.data.normalize import normalize_apigen_mt_row, normalize_xlam_row, parse_type


def test_parse_type():
    assert parse_type("str") == ({"type": "string"}, False)
    assert parse_type("int, optional") == ({"type": "integer"}, True)
    assert parse_type("Optional[float]") == ({"type": "float"}, True)
    assert parse_type("List[int]") == ({"type": "array", "items": {"type": "integer"}}, False)
    assert parse_type("Dict[str, Any]") == ({"type": "dict"}, False)
    assert parse_type("Union[str, None]") == ({"type": "string"}, True)
    st = Counter()
    assert parse_type("Frobnicator", st) == ({"type": "any"}, False) and st["type_unknown"] == 1


def _x(i, n_calls, tools=None):
    tools = tools or [{"name": f"tool_{i}", "description": f"Does thing {i}.", "parameters": {"q": {"type": "str", "description": "q"}}}]
    return {"id": i, "query": f"query number {i}", "tools": json.dumps(tools),
            "answers": json.dumps([{"name": tools[0]["name"], "arguments": {"q": "x"}}] * n_calls)}


def test_normalize_xlam_row():
    st = Counter()
    row = normalize_xlam_row(_x(1, 2), st)
    fn = row["tools"][0]["function"]
    assert row["tools"][0]["type"] == "function"
    assert fn["description"].endswith(PY_HINT) and fn["parameters"]["type"] == "dict"
    assert fn["parameters"]["required"] == ["q"]
    assert row["meta"]["n_calls"] == 2 and len(row["messages"][1]["tool_calls"]) == 2
    bad = _x(2, 1)
    bad["answers"] = json.dumps([{"name": "nope", "arguments": {}}])
    assert normalize_xlam_row(bad, st) is None and st["xlam_reject_call_not_in_tools"] == 1
    bad = _x(3, 1)
    bad["answers"] = json.dumps([{"name": "tool_3", "arguments": {"zzz": 1}}])
    assert normalize_xlam_row(bad, st) is None and st["xlam_reject_arg_not_in_schema"] == 1


def test_stratified_sample_and_redistribution():
    rows = [normalize_xlam_row(_x(i, n), Counter()) for i, n in enumerate([1] * 50 + [2] * 30 + [3] * 5)]
    picked, take = stratified_sample(rows, 40, {"1": 0.5, "2": 0.3, "3+": 0.2}, random.Random(42))
    assert len(picked) == 40
    assert take == {"1": 23, "2": 12, "3+": 5}  # 3+ short by 3 -> goes to "1" first


def test_val_split():
    assert val_split({"calls": 20000, "negatives": 3000}, 1000) == {"calls": 870, "negatives": 130}


def test_negatives_have_no_keyword_overlap():
    pool = [normalize_xlam_row(_x(i, 1, [{"name": n, "description": d, "parameters": {"q": {"type": "str"}}}]), Counter())
            for i, (n, d) in enumerate([("get_weather", "Weather forecast for a city"),
                                        ("convert_currency", "Convert money between currencies"),
                                        ("search_recipes", "Find cooking recipes"),
                                        ("stock_quote", "Latest stock price"),
                                        ("translate_text", "Translate text between languages")])]
    cand = [dict(pool[0], messages=[{"role": "user", "content": "What is the weather forecast in Oslo?"}, pool[0]["messages"][1]])]
    cfg = {"tools_per_example": [2, 3], "min_keyword_len": 4, "reply_templates": ["None of the available tools can do this. x"]}
    st = Counter()
    negs = build_negatives(cand, pool, 1, cfg, random.Random(0), st)
    assert len(negs) == 1
    names = {t["function"]["name"] for t in negs[0]["tools"]}
    assert "get_weather" not in names and 2 <= len(names) <= 3
    assert negs[0]["messages"][1]["content"].startswith("None of the available tools can do this.")
    assert "tool_calls" not in negs[0]["messages"][1]
    q = keywords("What is the weather forecast in Oslo?", 4)
    for t in negs[0]["tools"]:
        assert not (q & (keywords(t["function"]["name"], 4) | keywords(t["function"]["description"], 4)))


def test_apigen_mt_row():
    raw = {"system": "policy", "tools": json.dumps([{"name": "find_user", "description": "d",
                                                     "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}]),
           "conversations": [{"from": "human", "value": "hi, I'm a@b.c"},
                             {"from": "function_call", "value": json.dumps({"name": "find_user", "arguments": {"email": "a@b.c"}})},
                             {"from": "observation", "value": "{\"id\": 1}"},
                             {"from": "gpt", "value": "Found you."}]}
    row = normalize_apigen_mt_row(raw, 0, Counter())
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert row["tools"][0]["function"]["parameters"]["type"] == "dict"
    assert row["meta"]["n_calls"] == 1


def test_xlam_params_named_type_or_properties():
    # xLAM-60k has 2,572 tools with a parameter literally named "type" (and 19 named "properties").
    from tle.data.normalize import convert_tool
    tool = {"name": "search", "description": "Search.", "parameters": {
        "type": {"description": "Kind of item.", "type": "str", "default": "all"},
        "properties": {"description": "Fields.", "type": "List[str]"},
        "q": {"description": "Query.", "type": "str"}}}
    p = convert_tool(tool)["function"]["parameters"]
    assert p["type"] == "dict"
    assert set(p["properties"]) == {"type", "properties", "q"}
    assert p["properties"]["properties"] == {"type": "array", "items": {"type": "string"}, "description": "Fields."}
    assert sorted(p["required"]) == ["properties", "q"]
