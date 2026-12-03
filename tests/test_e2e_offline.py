"""End-to-end check of the analysis pipeline on REAL BFCL score files, with no model and no API.

Synthetic model outputs (built from ground truth, then deliberately broken) are written in
BFCL's result layout and scored by the installed `bfcl evaluate`. Then `tle analyze` and
`tle report` run on the result, in a temporary copy of the repo, so nothing reaches the real
runs/ or reports/. This checks the real file formats, error_type strings, header
consistency, labels, paired McNemar and README generation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tle import bfcl as B
from tle.analysis.failures import parse_call
from tle.config import REPO_ROOT

KEY = "Qwen/Qwen3-4B-Instruct-2507-FC"
MODEL_DIR = KEY.replace("/", "_")


def _tc(name: str, args: dict) -> str:
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


def _ast_answer(gt: list[dict]) -> str:
    calls = []
    for item in gt:
        (fn, params), = item.items()
        args = {k: v[0] for k, v in params.items() if v and v[0] != ""}
        calls.append(_tc(fn, args))
    return "\n".join(calls)


def _mt_answer(gt_turns: list[list[str]], order: dict[str, list[str]]) -> list[list[str]]:
    out = []
    for turn in gt_turns:
        calls = [parse_call(s, order) for s in turn]
        out.append(["\n".join(_tc(n, a) for n, a in calls), "Done."])
    return out


def _write_run(root: Path, run_id: str, label: str, results: dict[str, list[dict]], n_cases: int) -> Path:
    from bfcl_eval.utils import get_directory_structure_by_category

    run = root / "runs" / run_id
    for cat, rows in results.items():
        d = run / "result" / MODEL_DIR / get_directory_structure_by_category(cat)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"BFCL_v4_{cat}_result.json").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "run_id": run_id, "kind": "full", "status": "done", "model_key": label, "model_label": label,
        "bfcl_key": KEY, "categories": list(results), "n_cases": n_cases, "wall_time_s": 1800.0,
        "created_utc": f"2026-12-02T00:00:0{1 if label == 'tuned' else 0}+00:00",
        "gpu": {"name": "NVIDIA L4", "count": 1}, "repeat": 1,
    }), encoding="utf-8")
    return run


def _evaluate(root: Path, run: Path, cats: list[str]) -> None:
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(root), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    rel = run.relative_to(root).as_posix()
    cmd = [sys.executable, "-m", "bfcl_eval", "evaluate", "--model", KEY, "--test-category", ",".join(cats),
           "--result-dir", f"{rel}/result", "--score-dir", f"{rel}/score", "--partial-eval"]
    p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    shutil.copy(REPO_ROOT / "README.md", root / "README.md")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    pricing = (root / "configs" / "pricing.yaml").read_text(encoding="utf-8")
    pricing = pricing.replace('"NVIDIA L4":\n    usd_per_hr: null', '"NVIDIA L4":\n    usd_per_hr: 1.0')
    (root / "configs" / "pricing.yaml").write_text(pricing, encoding="utf-8")

    sp = B.load_entries("simple_python")[:6]
    irr = B.load_entries("irrelevance")[:3]
    mt = B.load_entries("multi_turn_base")[:2]
    gt_sp = B.load_possible_answers("simple_python")
    gt_mt = B.load_possible_answers("multi_turn_base")
    order = {f["name"]: list(f["parameters"]["properties"]) for e in mt for f in e["function"]}

    def sp_rows(broken: set[int]) -> list[dict]:
        rows = []
        for i, e in enumerate(sp):
            good = _ast_answer(gt_sp[e["id"]])
            if i in broken:
                fn = next(iter(gt_sp[e["id"]][0]))
                good = {1: "I am not sure how to do that.",                     # no_call
                        2: _tc(fn, {"nonexistent_param": 1}),                   # hallucinated arg / missing
                        3: _tc("totally_made_up_fn", {}),                       # hallucinated_function
                        4: "<tool_call>\n{not json}\n</tool_call>"}[i]          # empty decode -> no_call
            rows.append({"id": e["id"], "result": good, "input_token_count": 100, "output_token_count": 20, "latency": 0.1})
        return rows

    def irr_rows(spurious: bool) -> list[dict]:
        out = []
        for i, e in enumerate(irr):
            res = _tc(e["function"][0]["name"], {}) if (spurious and i == 0) else "None of the tools fit."
            out.append({"id": e["id"], "result": res, "input_token_count": 50, "output_token_count": 10, "latency": 0.1})
        return out

    def mt_rows(fail_second: bool) -> list[dict]:
        out = []
        for i, e in enumerate(mt):
            turns = _mt_answer(gt_mt[e["id"]], order)
            if fail_second and i == 1:
                turns = [[t[0].split("\n</tool_call>")[0] + "\n</tool_call>", "Done."] if t else t for t in turns]
                turns[-1] = ["I'm done."]
            out.append({"id": e["id"], "result": turns, "input_token_count": [[10] * len(t) for t in turns],
                        "output_token_count": [[5] * len(t) for t in turns], "latency": [[0.1] * len(t) for t in turns]})
        return out

    cats = ["simple_python", "irrelevance", "multi_turn_base"]
    base = _write_run(root, "20261202_base_test000", "base",
                      {"simple_python": sp_rows({1, 2, 3, 4}), "irrelevance": irr_rows(True), "multi_turn_base": mt_rows(True)}, 11)
    tuned = _write_run(root, "20261202_tuned_test000", "tuned",
                       {"simple_python": sp_rows({2}), "irrelevance": irr_rows(False), "multi_turn_base": mt_rows(False)}, 11)
    for run in (base, tuned):
        _evaluate(root, run, cats)

    env = {**os.environ, "TLE_REPO_ROOT": str(root), "BFCL_PROJECT_ROOT": str(root), "PYTHONIOENCODING": "utf-8"}
    for cmd in ("analyze", "report"):
        p = subprocess.run([sys.executable, "-m", "tle", cmd], cwd=root, env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return root


def test_scores_parse_and_metrics(e2e):
    an = json.loads((e2e / "reports" / "analysis.json").read_text(encoding="utf-8"))
    base, tuned = an["models"]["base"], an["models"]["tuned"]
    assert base["per_category"]["simple_python"]["n"] == 6
    assert base["per_category"]["simple_python"]["acc"] == pytest.approx(2 / 6)
    assert tuned["per_category"]["simple_python"]["acc"] == pytest.approx(5 / 6)
    assert tuned["per_category"]["irrelevance"]["acc"] == 1.0
    assert base["per_category"]["irrelevance"]["acc"] == pytest.approx(2 / 3)
    # ground-truth multi-turn answers pass BFCL's state checker
    assert tuned["per_category"]["multi_turn_base"]["acc"] == 1.0
    assert base["per_category"]["multi_turn_base"]["acc"] == 0.5
    p = an["paired"]["tuned"]["per_category"]["simple_python"]
    assert (p["fixed"], p["regressed"]) == (3, 0)
    assert tuned["cost"]["usd_per_1k"] == pytest.approx(0.5 / 11 * 1000)


def test_failure_labels_from_real_error_types(e2e):
    an = json.loads((e2e / "reports" / "analysis.json").read_text(encoding="utf-8"))
    labels = an["models"]["base"]["failures"]["labels"]
    assert labels.get("no_call") == 2
    assert labels.get("hallucinated_function") == 1
    assert labels.get("spurious_call") == 1
    assert labels.get("other", 0) == 0
    assert sum(labels.values()) == an["models"]["base"]["failures"]["n"] == 6


def test_report_outputs(e2e):
    readme = (e2e / "README.md").read_text(encoding="utf-8")
    assert "Qwen3-1.7B + LoRA (tuned)" in readme and "McNemar" in readme
    assert "_No results yet" not in readme
    for name in ("accuracy_vs_cost", "per_category", "failure_breakdown", "fixed_vs_regressed"):
        assert (e2e / "reports" / "figures" / f"{name}.png").exists()
        assert (e2e / "reports" / "figures" / f"{name}.svg").exists()
    samples = (e2e / "reports" / "failure_samples.md").read_text(encoding="utf-8")
    assert samples.count("## `") == 1  # tuned has a single failure label; samples focus on tuned/api
    assert "nonexistent_param" in samples
    assert (e2e / "runs" / "20261202_base_test000" / "metrics.json").exists()


def test_reproduce_is_deterministic(e2e):
    before = (e2e / "reports" / "results.md").read_text(encoding="utf-8")
    env = {**os.environ, "TLE_REPO_ROOT": str(e2e), "BFCL_PROJECT_ROOT": str(e2e), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-m", "tle", "reproduce"], cwd=e2e, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert (e2e / "reports" / "results.md").read_text(encoding="utf-8") == before
