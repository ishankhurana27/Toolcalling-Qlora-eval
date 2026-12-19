"""MCP transfer test: do BFCL-style tool-calling gains carry over to a real MCP server?

Tasks live in configs/mcp_transfer/tasks.yaml. Each task runs against a fresh `tle-demo-tools`
server with a fixed clock. Expected values come from running the task's oracle calls on that
same server, so nothing in the grading is computed by hand. See the YAML header for the rules.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import anyio
import yaml
from mcp import Client

from tle.mcp_demo.agent import DECLINE_PREFIX, AgentResult, run_agent
from tle.mcp_demo.backends import Backend
from tle.mcp_demo.server import build_server

REL_TOL = 0.01   # numbers in answers may be rounded: 1% relative ...
ABS_TOL = 0.005  # ... with a small absolute floor for values near zero
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


@dataclass
class Task:
    id: str
    kind: str
    expect: str                      # call | no_call | answer
    turns: list[str]
    oracle: list[list[Any]] = field(default_factory=list)
    contains: list[Any] = field(default_factory=list)


@dataclass
class Check:
    """One expected value: a number, or a list of acceptable strings."""
    number: float | None = None
    strings: list[str] | None = None

    def label(self) -> str:
        return f"{self.number:g}" if self.number is not None else " | ".join(self.strings or [])


def load_tasks(path: str | Path) -> tuple[dt.datetime, list[Task]]:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    now = dt.datetime.fromisoformat(d["fixed_now"])
    tasks = []
    for t in d["tasks"]:
        turns = t.get("turns") or [t["q"]]
        tasks.append(Task(t["id"], t["kind"], t["expect"], turns, t.get("oracle") or [], t.get("contains") or []))
    return now, tasks


def make_server(now: dt.datetime):
    return build_server(now=lambda: now)


# ---------------- expected values ----------------

def _hhmm_variants(iso: str) -> list[str]:
    t = dt.datetime.fromisoformat(iso)
    h12 = t.hour % 12 or 12
    ap = "am" if t.hour < 12 else "pm"
    out = [t.strftime("%H:%M"), f"{h12}:{t.minute:02d} {ap}", f"{h12}:{t.minute:02d}{ap}", f"{h12}:{t.minute:02d}"]
    out += [f"{h12} {ap}", f"{h12}{ap}"] if t.minute == 0 else []
    return list(dict.fromkeys(out))


def _date_variants(iso: str) -> list[str]:
    d = dt.datetime.fromisoformat(iso).date()
    month, day = d.strftime("%B"), d.day
    suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return [d.isoformat(), f"{month} {day}", f"{day} {month}", f"{day}{suffix} {month}", f"{month} {day}{suffix}",
            f"{month[:3]} {day}", f"{day} {month[:3]}", d.strftime("%d/%m/%Y"), d.strftime("%m/%d/%Y")]


def _take(result: dict[str, Any], take: str) -> Check:
    if take in ("result", "days"):
        return Check(number=float(result[take]))
    if take == "time":
        return Check(strings=_hhmm_variants(result["datetime"]))
    if take == "date":
        return Check(strings=_date_variants(result["datetime"]))
    if take == "weekday":
        return Check(strings=[result["weekday"]])
    if take.startswith("text:"):
        return Check(strings=take[5:].split("|"))
    raise ValueError(f"unknown take {take!r}")


async def expected_checks(task: Task, now: dt.datetime) -> list[Check]:
    """Run the oracle calls on a fresh server; return the checks plus the task's `contains`."""
    checks: list[Check] = []
    async with Client(make_server(now)) as c:
        for tool, args, take in task.oracle:
            res = await c.call_tool(tool, args)
            if res.is_error:
                raise ValueError(f"{task.id}: oracle call {tool}({args}) failed: {res.content}")
            if take:
                checks.append(_take(res.structured_content, take))
    for item in task.contains:
        checks.append(Check(strings=item if isinstance(item, list) else [item]))
    return checks


# ---------------- grading ----------------

def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text or ""):
        with contextlib.suppress(ValueError):
            out.append(float(m.replace(",", "")))
    return out


def has_value(text: str, chk: Check) -> bool:
    if chk.number is not None:
        v = abs(chk.number)
        return any(abs(abs(x) - v) <= max(REL_TOL * v, ABS_TOL) for x in numbers_in(text))
    # Digit boundaries, so "2:00" does not match inside "02:00" and "5 am" not inside "15 am".
    return any(re.search(rf"(?<!\d){re.escape(s)}(?!\d)", text or "", re.IGNORECASE) for s in chk.strings or [])


def grade(task: Task, checks: list[Check], results: list[AgentResult]) -> dict[str, Any]:
    steps = [s for r in results for s in r.tool_steps]
    final = results[-1]
    answer = final.answer or ""
    declined = answer.startswith(DECLINE_PREFIX)
    ended = final.stop_reason == "answer"
    ok_results = [s.result for s in steps if not s.is_error]
    detail: list[dict[str, Any]] = []
    if task.expect == "call":
        for chk in checks:
            g = any(has_value(r, chk) for r in ok_results)
            a = has_value(answer, chk)
            detail.append({"expected": chk.label(), "grounded": g, "in_answer": a})
        passed = ended and bool(checks) and all(d["grounded"] and d["in_answer"] for d in detail)
    else:
        for chk in checks:
            detail.append({"expected": chk.label(), "in_answer": has_value(answer, chk)})
        passed = ended and not steps
        if task.expect == "answer":
            passed = passed and not declined and bool(answer.strip()) and all(d["in_answer"] for d in detail)
    return {
        "passed": bool(passed),
        "called_tool": bool(steps),
        "n_calls": len(steps),
        "tool_errors": sum(s.is_error for s in steps),
        "unknown_tool": any(s.is_error and s.result.startswith("Error: there is no tool") for s in steps),
        "declined": declined,
        "stop_reason": final.stop_reason,
        "model_turns": sum(len(r.raw_outputs) for r in results),
        "checks": detail,
    }


# ---------------- running ----------------

async def run_task(task: Task, backend: Backend, now: dt.datetime, *, max_steps: int = 5,
                   system_prompt: str | None = None) -> list[AgentResult]:
    """All turns of one task on one fresh server; no chat history between turns (like the demo)."""
    results = []
    async with Client(make_server(now)) as client:
        for q in task.turns:
            results.append(await run_agent(client, backend, q, max_steps=max_steps, system_prompt=system_prompt))
    return results


def trace(results: list[AgentResult], queries: list[str]) -> list[dict[str, Any]]:
    return [{"query": q, "answer": r.answer, "stop_reason": r.stop_reason,
             "tool_steps": [asdict(s) for s in r.tool_steps], "raw_outputs": r.raw_outputs}
            for q, r in zip(queries, results, strict=True)]


def task_echo_problems(task: Task, checks: list[Check]) -> list[str]:
    """Expected numbers that already appear in the user's words would pass without any tool."""
    words = " ".join(task.turns)
    return [f"{task.id}: expected {c.label()} appears in the query" for c in checks
            if c.number is not None and has_value(words, c)]


def run_case(task: Task, backend: Backend, now: dt.datetime, *, max_steps: int = 5,
             system_prompt: str | None = None) -> dict[str, Any]:
    async def go():
        checks = await expected_checks(task, now)
        results = await run_task(task, backend, now, max_steps=max_steps, system_prompt=system_prompt)
        return checks, results
    checks, results = anyio.run(go)
    out = {"id": task.id, "kind": task.kind, "expect": task.expect, **grade(task, checks, results)}
    out["trace"] = trace(results, task.turns)
    return out


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)


# ---------------- summary ----------------

def summarize(cases: list[dict[str, Any]], ref: str = "base", n_resamples: int = 1000,
              seed: int = 42) -> dict[str, Any]:
    """Per-model pass rates (overall and per kind) with bootstrap CIs, and exact McNemar vs `ref`."""
    import numpy as np
    import pandas as pd

    from tle.analysis.metrics import bootstrap_ci, mcnemar_exact

    df = pd.DataFrame([{k: c[k] for k in ("model", "id", "kind", "expect", "passed", "called_tool", "n_calls",
                                           "tool_errors", "unknown_tool", "declined", "stop_reason",
                                           "model_turns", "seconds")} for c in cases])
    kinds = list(dict.fromkeys(df["kind"]))
    models = list(dict.fromkeys(df["model"]))

    def rate(sub: pd.DataFrame) -> dict[str, Any]:
        x = sub["passed"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(x, n_resamples=n_resamples, seed=seed)
        return {"n": int(x.size), "passed": int(x.sum()), "acc": float(x.mean()), "ci": [lo, hi]}

    out: dict[str, Any] = {"models": models, "kinds": kinds, "per_model": {}, "paired": {}}
    for m in models:
        d = df[df["model"] == m]
        call, no_call, answer = d[d["expect"] == "call"], d[d["expect"] == "no_call"], d[d["expect"] == "answer"]
        out["per_model"][m] = {
            "overall": rate(d),
            "by_kind": {k: rate(d[d["kind"] == k]) for k in kinds},
            "call_tasks_with_a_tool_call": float(call["called_tool"].mean()) if len(call) else None,
            "no_call_tasks_without_a_call": float((~no_call["called_tool"]).mean()) if len(no_call) else None,
            "answer_tasks_declined": float(answer["declined"].mean()) if len(answer) else None,
            "tool_errors": int(d["tool_errors"].sum()),
            "unknown_tool_calls": int(d["unknown_tool"].sum()),
            "stop_reasons": {k: int(v) for k, v in d["stop_reason"].value_counts().items()},
            "mean_model_turns": float(d["model_turns"].mean()),
            "p50_seconds": float(np.median(d["seconds"])),
        }
    for m in models:
        if m == ref:
            continue
        a = df[df["model"] == ref].set_index("id")
        b = df[df["model"] == m].set_index("id")
        ids = a.index.intersection(b.index)

        def pair(idx: Any, a: pd.DataFrame = a, b: pd.DataFrame = b) -> dict[str, Any]:
            pa, pb = a.loc[idx, "passed"].astype(bool), b.loc[idx, "passed"].astype(bool)
            fixed, regressed = int((~pa & pb).sum()), int((pa & ~pb).sum())
            return {"n": int(len(idx)), "delta": float(pb.mean() - pa.mean()), "fixed": fixed,
                    "regressed": regressed, "p": mcnemar_exact(regressed, fixed)}

        out["paired"][m] = {"overall": pair(ids),
                            "by_kind": {k: pair(ids[a.loc[ids, "kind"] == k]) for k in kinds}}
    return out
