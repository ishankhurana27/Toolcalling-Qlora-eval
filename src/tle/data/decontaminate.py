"""Remove training rows that overlap any BFCL test prompt (SPEC "Training data").

Scans every test file shipped inside the installed bfcl_eval package (all categories,
including ones we do not evaluate; possible_answer/ is skipped). Rules, first match wins:

  exact       normalized user query equals a BFCL question
  near_dup    MinHash (word 5-gram shingles, 128 perms) estimated Jaccard >= 0.6
  same_task   a tool name in the row matches a BFCL function name AND
              rapidfuzz token_set_ratio(query, that function's BFCL question) >= 70

Normalization: lowercase, punctuation removed, whitespace collapsed.
Queries shorter than the shingle size use one shingle (the whole query).
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tle.data.normalize import tool_names, user_queries

log = logging.getLogger(__name__)

_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    return _WS.sub(" ", _PUNCT.sub("", s.lower())).strip()


def normalize_fn_name(name: str) -> str:
    return name.lower().replace(".", "_")


def shingles(norm: str, k: int) -> set[str]:
    words = norm.split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


@dataclass
class BfclIndex:
    questions: list[dict[str, Any]] = field(default_factory=list)  # {text, norm, file, id}
    exact: dict[str, int] = field(default_factory=dict)  # norm -> question idx
    fn_to_questions: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    files_scanned: list[str] = field(default_factory=list)


def _iter_records(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _user_texts(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        if obj.get("role") == "user" and isinstance(obj.get("content"), str):
            out.append(obj["content"])
        else:
            for v in obj.values():
                out.extend(_user_texts(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_user_texts(v))
    return out


def _function_names(rec: dict[str, Any]) -> list[str]:
    fns = rec.get("function")
    if isinstance(fns, list):
        return [f["name"] for f in fns if isinstance(f, dict) and "name" in f]
    return []


def build_bfcl_index(data_dir: Path) -> BfclIndex:
    idx = BfclIndex()
    files = sorted(p for p in data_dir.rglob("*.json") if "possible_answer" not in p.parts)
    func_doc_names: set[str] = set()
    for path in files:
        try:
            records = _iter_records(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            log.warning("Skipping unparseable BFCL file %s", path)
            continue
        idx.files_scanned.append(str(path.relative_to(data_dir)).replace("\\", "/"))
        is_func_doc = "multi_turn_func_doc" in path.parts
        for rec in records:
            if not isinstance(rec, dict):
                continue
            if is_func_doc:
                if "name" in rec:
                    func_doc_names.add(normalize_fn_name(rec["name"]))
                continue
            fn_names = [normalize_fn_name(n) for n in _function_names(rec)]
            for text in _user_texts(rec.get("question", rec)):
                norm = normalize_text(text)
                if not norm:
                    continue
                qi = len(idx.questions)
                idx.questions.append({"text": text, "norm": norm, "file": path.name, "id": rec.get("id")})
                idx.exact.setdefault(norm, qi)
                for fn in fn_names:
                    idx.fn_to_questions[fn].add(qi)
    # Multi-turn entries reference their tools through involved_classes, not inline docs:
    # tie every func-doc name to all multi-turn questions so same_task still applies.
    mt_q = {i for i, q in enumerate(idx.questions) if q["file"].startswith("BFCL_v4_multi_turn")}
    for fn in func_doc_names:
        idx.fn_to_questions[fn] |= mt_q
    return idx


def decontaminate(
    rows: list[dict[str, Any]], index: BfclIndex, cfg: dict[str, Any], seed: int = 42
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasketch import MinHash, MinHashLSH
    from rapidfuzz import fuzz

    mh_cfg = cfg["minhash"]
    k, num_perm, jthr = int(mh_cfg["shingle_words"]), int(mh_cfg["num_perm"]), float(mh_cfg["jaccard_threshold"])
    st_thr = float(cfg["same_task"]["token_set_ratio_threshold"])

    def minhash(norm: str) -> MinHash:
        m = MinHash(num_perm=num_perm, seed=1)
        for sh in shingles(norm, k):
            m.update(sh.encode("utf-8"))
        return m

    lsh = MinHashLSH(threshold=jthr, num_perm=num_perm)
    bfcl_mh: list[MinHash] = []
    for qi, q in enumerate(index.questions):
        m = minhash(q["norm"])
        bfcl_mh.append(m)
        lsh.insert(str(qi), m, check_duplication=False)

    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    counts = {"exact": 0, "near_dup": 0, "same_task": 0}
    for row in rows:
        hit = None
        norms = [normalize_text(q) for q in user_queries(row)]
        for norm in norms:
            if cfg.get("exact", True) and norm in index.exact:
                hit = ("exact", index.exact[norm], 1.0)
                break
        if hit is None:
            for norm in norms:
                m = minhash(norm)
                best = max(((int(c), m.jaccard(bfcl_mh[int(c)])) for c in lsh.query(m)), key=lambda x: x[1], default=None)
                if best and best[1] >= jthr:
                    hit = ("near_dup", best[0], best[1])
                    break
        if hit is None:
            names = {normalize_fn_name(n) for n in tool_names(row)}
            for name in names & index.fn_to_questions.keys():
                for qi in index.fn_to_questions[name]:
                    for norm in norms:
                        score = fuzz.token_set_ratio(norm, index.questions[qi]["norm"])
                        if score >= st_thr:
                            hit = ("same_task", qi, score / 100.0)
                            break
                    if hit:
                        break
                if hit:
                    break
        if hit is None:
            kept.append(row)
        else:
            rule, qi, score = hit
            counts[rule] += 1
            q = index.questions[qi]
            removed.append({
                "rule": rule, "score": round(score, 3), "train_id": row["id"],
                "train_query": user_queries(row)[0] if user_queries(row) else "",
                "bfcl_file": q["file"], "bfcl_id": q["id"], "bfcl_question": q["text"],
            })

    rng = random.Random(seed)
    examples = rng.sample(removed, min(int(cfg.get("report_examples", 10)), len(removed)))
    summary = {
        "rows_in": len(rows),
        "rows_kept": len(kept),
        "removed_by_rule": counts,
        "thresholds": {
            "exact": "normalized string equality",
            "minhash_num_perm": num_perm,
            "shingle_words": k,
            "jaccard_threshold": jthr,
            "same_task_token_set_ratio": st_thr,
        },
        "bfcl_questions_indexed": len(index.questions),
        "bfcl_function_names_indexed": len(index.fn_to_questions),
        "bfcl_files_scanned": index.files_scanned,
        "removed_examples": examples,
    }
    return kept, summary


def remove_transfer_overlap(
    rows: list[dict[str, Any]], task_queries: list[str], threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop rows whose user text is the same as or close to an MCP transfer test query (v3).

    token_sort_ratio compares whole strings (word order ignored), so "convert 5 kg to pounds"
    style paraphrases go, but rows that merely share a few words stay.
    """
    from rapidfuzz import fuzz, process

    targets = [normalize_text(q) for q in task_queries]
    kept, removed = [], []
    for row in rows:
        hit = None
        for q in user_queries(row):
            best = process.extractOne(normalize_text(q), targets, scorer=fuzz.token_sort_ratio, score_cutoff=threshold)
            if best:
                hit = (q, task_queries[best[2]], best[1])
                break
        if hit:
            removed.append({"train_id": row["id"], "train_query": hit[0], "task_query": hit[1],
                            "score": round(hit[2] / 100.0, 3)})
        else:
            kept.append(row)
    return kept, {"removed": len(removed), "threshold": threshold, "examples": removed[:20]}


def write_report(summary: dict[str, Any], path: Path, bfcl_version: str) -> None:
    c = summary["removed_by_rule"]
    t = summary["thresholds"]
    lines = [
        "# Decontamination report",
        "",
        "Generated by `python -m tle decontam`. Do not edit by hand.",
        "",
        f"- BFCL source: `bfcl-eval=={bfcl_version}`, {len(summary['bfcl_files_scanned'])} test files, "
        f"{summary['bfcl_questions_indexed']} user questions, {summary['bfcl_function_names_indexed']} function names",
        f"- Training pool rows in: {summary['rows_in']}; kept: {summary['rows_kept']}",
        "",
        "## Removed per rule (first match wins)",
        "",
        "| Rule | Threshold | Rows removed |",
        "| --- | --- | ---: |",
        f"| exact | {t['exact']} | {c['exact']} |",
        f"| near_dup | MinHash Jaccard >= {t['jaccard_threshold']} ({t['shingle_words']}-word shingles, {t['minhash_num_perm']} perms) | {c['near_dup']} |",
        f"| same_task | function-name match and token_set_ratio >= {t['same_task_token_set_ratio']:g} | {c['same_task']} |",
    ]
    mt = summary.get("mcp_transfer")
    if mt:
        lines.append(f"| mcp_transfer | token_sort_ratio >= {mt['threshold']:g} against an MCP transfer test query "
                     f"(applied after the BFCL rules) | {mt['removed']} |")
    lines += [
        "",
        f"## {len(summary['removed_examples'])} random removed examples (seed 42)",
        "",
    ]
    for i, ex in enumerate(summary["removed_examples"], 1):
        lines += [
            f"**{i}. {ex['rule']}** (score {ex['score']}), train `{ex['train_id']}` vs BFCL `{ex['bfcl_id']}` ({ex['bfcl_file']})",
            "",
            f"- train: {ex['train_query']!r}",
            f"- BFCL: {ex['bfcl_question']!r}",
            "",
        ]
    if mt and mt["examples"]:
        lines += ["## Rows removed for the MCP transfer test", ""]
        lines += [f"- {ex['score']}: train {ex['train_query']!r} vs task {ex['task_query']!r}" for ex in mt["examples"]]
        lines += [""]
    lines += ["## BFCL files scanned", ""] + [f"- `{f}`" for f in summary["bfcl_files_scanned"]] + [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
