"""MCP transfer test: task file sanity, expected values, grading rules and the summary."""

from __future__ import annotations

import json
from collections import Counter

import anyio
import pytest

from tle.config import REPO_ROOT
from tle.mcp_demo.agent import DECLINE_PREFIX, AgentResult, ToolStep
from tle.mcp_demo.backends import ScriptedBackend
from tle.mcp_demo.transfer import (
    Check,
    Task,
    expected_checks,
    grade,
    has_value,
    load_tasks,
    numbers_in,
    run_case,
    summarize,
    task_echo_problems,
)

TASKS = REPO_ROOT / "configs" / "mcp_transfer" / "tasks.yaml"


def call(name: str, args: dict) -> str:
    return f'<tool_call>\n{{"name": "{name}", "arguments": {json.dumps(args)}}}\n</tool_call>'


@pytest.fixture(scope="module")
def loaded():
    now, tasks = load_tasks(TASKS)
    checks = {t.id: anyio.run(expected_checks, t, now) for t in tasks}
    return now, tasks, checks


def test_task_file_shape(loaded):
    _, tasks, checks = loaded
    assert len(tasks) == 100
    assert len({t.id for t in tasks}) == 100
    assert Counter(t.kind for t in tasks) == {"single": 25, "parallel": 15, "chained": 10, "notes": 10,
                                              "irrelevant": 15, "no_tool": 10, "hinglish": 15}
    for t in tasks:
        assert t.expect in {"call", "no_call", "answer"}
        if t.expect == "call":
            assert t.oracle and checks[t.id], t.id
        else:
            assert not t.oracle, t.id


def test_no_expected_number_is_in_the_query(loaded):
    _, tasks, checks = loaded
    assert [p for t in tasks for p in task_echo_problems(t, checks[t.id])] == []


def test_expected_values_come_from_the_tools(loaded):
    _, _, checks = loaded
    assert checks["s01"][0].number == pytest.approx(11.023113)
    assert checks["c01"][0].number == 16          # fixed clock: 2026-12-16
    assert "15:30" in checks["s15"][0].strings    # Asia/Kolkata at 10:00 UTC
    assert checks["s16"][0].strings == ["Wednesday"]


def test_matching():
    assert numbers_in("It is 1,048,576 or -3.5") == [1048576.0, -3.5]
    assert has_value("about 11.02 pounds", Check(number=11.023113))
    assert not has_value("about 12 pounds", Check(number=11.023113))
    assert has_value("75 days ago", Check(number=-75))
    assert not has_value("it is 02:00 in LA", Check(strings=["2:00"]))
    assert has_value("2026-12-16T14:00:00+04:00", Check(strings=["14:00"]))
    assert has_value("It is 2:00 PM in Dubai", Check(strings=["2:00 pm"]))


def _res(answer, steps=(), stop="answer"):
    return AgentResult(answer=answer, stop_reason=stop, tool_steps=list(steps), raw_outputs=["x"])


def test_grade_call_needs_grounding_and_answer():
    t = Task("x", "single", "call", ["q"])
    chk = [Check(number=420.0)]
    ok = ToolStep("calculate", {}, '{"result": 420.0}', False)
    assert grade(t, chk, [_res("It is 420.", [ok])])["passed"]
    assert not grade(t, chk, [_res("It is 420.")])["passed"]                    # right number, no tool
    assert not grade(t, chk, [_res("It is 430.", [ok])])["passed"]            # tool right, answer wrong
    bad = ToolStep("calculate", {}, "division by zero", True)
    assert not grade(t, chk, [_res("It is 420.", [bad])])["passed"]             # only an error result
    assert not grade(t, chk, [_res(None, [ok], stop="max_steps")])["passed"]


def test_grade_no_call_and_answer():
    t = Task("i", "irrelevant", "no_call", ["q"])
    assert grade(t, [], [_res(DECLINE_PREFIX + " Sorry.")])["passed"]
    assert not grade(t, [], [_res("ok", [ToolStep("calculate", {}, "{}", False)])])["passed"]
    a = Task("t", "no_tool", "answer", ["q"])
    assert grade(a, [Check(strings=["Canberra"])], [_res("Canberra.")])["passed"]
    assert not grade(a, [Check(strings=["Canberra"])], [_res(DECLINE_PREFIX + " Canberra")])["passed"]


def test_run_case_end_to_end(loaded):
    now, tasks, _ = loaded
    task = next(t for t in tasks if t.id == "n03")  # two turns, state lives on the MCP server
    backend = ScriptedBackend([
        call("add_note", {"title": "Wifi", "text": "the password is tulip42"}), "Saved.",
        call("search_notes", {"query": "wifi"}), "Your wifi password is tulip42.",
    ])
    case = run_case(task, backend, now)
    assert case["passed"] and case["n_calls"] == 2 and len(case["trace"]) == 2
    # without the tools, the same answer fails
    case2 = run_case(task, ScriptedBackend(["Saved.", "Your wifi password is tulip42."]), now)
    assert not case2["passed"]


def test_summarize_pairs():
    def c(model, id_, passed, kind="single"):
        return {"model": model, "id": id_, "kind": kind, "expect": "call", "passed": passed, "called_tool": True,
                "n_calls": 1, "tool_errors": 0, "unknown_tool": False, "declined": False, "stop_reason": "answer",
                "model_turns": 2, "seconds": 1.0}
    cases = [c("base", "a", True), c("base", "b", False), c("base", "c", False),
             c("tuned_v2", "a", True), c("tuned_v2", "b", True), c("tuned_v2", "c", True)]
    s = summarize(cases, n_resamples=50)
    assert s["per_model"]["base"]["overall"]["passed"] == 1
    p = s["paired"]["tuned_v2"]["overall"]
    assert (p["fixed"], p["regressed"]) == (2, 0) and p["p"] == pytest.approx(0.5)
