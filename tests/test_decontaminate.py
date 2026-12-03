import json
from pathlib import Path

from tle.data.chat_format import assistant_tool_call_message
from tle.data.decontaminate import build_bfcl_index, decontaminate, normalize_text, shingles

CFG = {"exact": True, "minhash": {"num_perm": 128, "shingle_words": 5, "jaccard_threshold": 0.6},
       "same_task": {"token_set_ratio_threshold": 70}, "report_examples": 10}


def _bfcl_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    (d / "possible_answer").mkdir(parents=True)
    rows = [
        {"id": "simple_python_0", "question": [[{"role": "user", "content": "Find the area of a triangle with a base of 10 units and height of 5 units."}]],
         "function": [{"name": "calculate_triangle_area", "description": "x", "parameters": {}}]},
        {"id": "simple_python_1", "question": [[{"role": "user", "content": "Calculate the factorial of 5 using math functions."}]],
         "function": [{"name": "math.factorial", "description": "x", "parameters": {}}]},
        {"id": "multi_turn_base_0", "question": [[{"role": "user", "content": "Move final_report.pdf into the temp directory"}],
                                                 [{"role": "user", "content": "Now grep it for budget analysis"}]]},
    ]
    (d / "BFCL_v4_simple_python.json").write_text("\n".join(json.dumps(r) for r in rows[:2]), encoding="utf-8")
    (d / "BFCL_v4_multi_turn_base.json").write_text(json.dumps(rows[2]), encoding="utf-8")
    # possible_answer must be ignored even if it contains questions
    (d / "possible_answer" / "BFCL_v4_simple_python.json").write_text(
        json.dumps({"id": "x", "question": [[{"role": "user", "content": "SHOULD NOT BE INDEXED"}]]}), encoding="utf-8")
    (d / "multi_turn_func_doc").mkdir()
    (d / "multi_turn_func_doc" / "gorilla_file_system.json").write_text(json.dumps({"name": "grep"}), encoding="utf-8")
    return d


def _row(rid: str, query: str, tools: list[str]) -> dict:
    return {"id": rid, "slice": "calls", "messages": [
        {"role": "user", "content": query},
        assistant_tool_call_message([{"name": tools[0], "arguments": {}}])],
        "tools": [{"type": "function", "function": {"name": t, "description": "", "parameters": {}}} for t in tools]}


def test_normalize_and_shingles():
    assert normalize_text("  Find the AREA, of a   triangle!! ") == "find the area of a triangle"
    assert normalize_text("don't-stop") == "dontstop"
    assert shingles("a b c", 5) == {"a b c"}
    assert len(shingles("a b c d e f g", 5)) == 3


def test_rules(tmp_path):
    idx = build_bfcl_index(_bfcl_dir(tmp_path))
    assert all("possible_answer" not in f for f in idx.files_scanned)
    assert len(idx.questions) == 4
    rows = [
        _row("exact", "find the area of a TRIANGLE with a base of 10 units and height of 5 units", ["foo"]),
        _row("near", "Find the area of a triangle with a base of 10 units and height of 7 units.", ["foo"]),
        _row("same", "factorial of 5 please using math", ["math_factorial"]),
        _row("same_mt", "grep it for budget analysis now", ["grep"]),
        _row("keep1", "Factorial of 5", ["unrelated_tool"]),
        _row("keep2", "Book me a flight from Paris to Rome next Monday", ["book_flight"]),
    ]
    kept, summary = decontaminate(rows, idx, CFG)
    assert {r["id"] for r in kept} == {"keep1", "keep2"}
    assert summary["removed_by_rule"] == {"exact": 1, "near_dup": 1, "same_task": 2}
    rules = {e["train_id"]: e["rule"] for e in summary["removed_examples"]}
    assert rules == {"exact": "exact", "near": "near_dup", "same": "same_task", "same_mt": "same_task"}
