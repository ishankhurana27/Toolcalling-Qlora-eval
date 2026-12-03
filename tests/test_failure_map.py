import re
from pathlib import Path

from tle import bfcl as B
from tle.analysis.failures import label_multi_turn, label_single_turn, parse_call
from tle.config import load_config

FMAP = load_config("failure_map")


def test_map_covers_every_error_type_literal_in_installed_bfcl():
    """Keeps configs/failure_map.yaml in sync with the package's checker source."""
    src = Path(B.bfcl().__file__).parent / "eval_checker"
    found = set()
    for p in src.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        found |= set(re.findall(r'"error_type"\]?\s*[:=]\s*"([^"]+)"', text))
    found = {f for f in found if not f.startswith(("agentic:", "type_error:java", "type_error:js"))}
    known = set(FMAP["single_turn"]) | set(FMAP["multi_turn_fallback"])
    assert found, "no error types found: checker layout changed?"
    assert found <= known, f"unmapped: {sorted(found - known)}"


def test_labels_are_in_taxonomy():
    labels = set(FMAP["labels"])
    assert set(FMAP["single_turn"].values()) <= labels
    assert set(FMAP["multi_turn_fallback"].values()) <= labels


PROMPT = {"function": [{"name": "get_weather"}, {"name": "get_time"}]}
GT = [{"get_weather": {"city": ["Paris"]}}]


def st(error_type, decoded, raw="x", category="simple_python"):
    return label_single_turn({"error_type": error_type, "model_result_decoded": decoded,
                              "model_result_raw": raw, "prompt": PROMPT, "possible_answer": GT}, category, FMAP)[0]


def test_single_turn_labels():
    assert st("ast_decoder:decoder_failed", None, raw="<tool_call>\n{bad json\n</tool_call>") == "parse_error"
    assert st("ast_decoder:decoder_failed", None, raw="I think the weather is nice") == "no_call"
    assert st("simple_function_checker:wrong_count", "[]") == "no_call"
    assert st("simple_function_checker:wrong_func_name", "[{'get_time': {}}]") == "wrong_function"
    assert st("simple_function_checker:wrong_func_name", "[{'get_forecast': {}}]") == "hallucinated_function"
    assert st("parallel_function_checker_no_order:cannot_find_match", "[{'get_weather': {'city': 'Rome'}}]") == "wrong_arg_value"
    assert st("simple_function_checker:missing_required", "[{'get_weather': {}}]") == "missing_required_arg"
    assert st("simple_function_checker:unexpected_param", "[{'get_weather': {'x': 1}}]") == "hallucinated_arg"
    assert st("type_error:simple", "[{'get_weather': {'city': 1}}]") == "wrong_arg_type"
    assert st("value_error:string", "[{'get_weather': {'city': 'Rome'}}]") == "wrong_arg_value"
    assert st("irrelevance_error:decoder_success", "[{'get_weather': {}}]", category="irrelevance") == "spurious_call"
    assert st("relevance_error:decoder_failed", "[]", category="live_relevance") == "no_call"
    assert st("something:new", "[{'get_weather': {}}]") == "other"


TOOLS = [
    {"name": "cd", "parameters": {"properties": {"folder": {"type": "string"}}, "required": ["folder"]}},
    {"name": "mkdir", "parameters": {"properties": {"dir_name": {"type": "string"}}, "required": ["dir_name"]}},
    {"name": "ls", "parameters": {"properties": {"a": {"type": "boolean"}}, "required": []}},
    {"name": "sort", "parameters": {"properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
]


def mt(decoded, gt, et="multi_turn:instance_state_mismatch"):
    return label_multi_turn({"error": {"error_type": et}, "model_result_decoded": decoded, "possible_answer": gt}, TOOLS, FMAP)[0]


def test_parse_call_positional():
    order = {t["name"]: list(t["parameters"]["properties"]) for t in TOOLS}
    assert parse_call("sort('a.pdf')", order) == ("sort", {"file_name": "a.pdf"})
    assert parse_call("cd(folder='x')", order) == ("cd", {"folder": "x"})
    assert parse_call("not a call(", order) is None


def test_multi_turn_rules_in_table_order():
    gt = [["cd(folder='document')", "mkdir(dir_name='temp')"]]
    assert mt([[["cd(folder='document')", "ls(a=True)"]]], gt) == "wrong_function"
    assert mt([[["cd(folder='document')", "rmdir(dir_name='temp')", "mkdir(dir_name='temp')"]]], gt) == "hallucinated_function"
    assert mt([[["cd()", "mkdir(dir_name='temp')"]]], gt) == "missing_required_arg"
    assert mt([[["cd(folder='document', force=True)", "mkdir(dir_name='temp')"]]], gt) == "hallucinated_arg"
    assert mt([[["cd(folder=3)", "mkdir(dir_name='temp')"]]], gt) == "wrong_arg_type"
    assert mt([[["cd(folder='docs')", "mkdir(dir_name='temp')"]]], gt) == "wrong_arg_value"
    loop = [[["cd(folder='document')"], ["cd(folder='document')"], ["cd(folder='document')"], ["mkdir(dir_name='temp')"]]]
    assert mt(loop, gt) == "loop"
    assert mt([[["cd(folder='document')"]]], gt) == "premature_stop"
    assert mt([[["cd(folder='document')", "mkdir(dir_name='temp')"]]], gt) == "state_mismatch"
    assert mt(None, gt, et="multi_turn:force_terminated") == "loop"
    assert mt(None, gt, et="multi_turn:inference_error") == "other"
