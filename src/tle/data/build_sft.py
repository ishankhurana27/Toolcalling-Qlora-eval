"""Build the SFT pool (`make data`) and the final train/val files (after `make decontam`).

Pipeline:
  1. normalize xLAM rows; sample them stratified by call count (1 / 2 / 3+)
  2. build no-call negatives from *other* xLAM queries with unrelated tools swapped in
  2b. hard negatives: an xLAM query with the tools its answer calls removed, the row's other
      (same-sample, often same-domain) tools kept
  2c. ToolACE (Apache-2.0): single-exchange rows and whole conversations with tool results;
      conversations are split into one row per assistant turn after the val split
  3. optionally add APIGen-MT multi-turn rows (off by default: CC-BY-NC-4.0)
  4. write an oversampled pool to data/interim/pool.jsonl
  5. after decontamination: shuffle (seed 42), split val, trim to target sizes, write
     data/processed/{train,val}.jsonl and data/manifest.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tle.config import load_config, repo_path
from tle.data.chat_format import assistant_text_message
from tle.data.chat_format import PY_HINT
from tle.data.normalize import (
    expand_steps,
    normalize_apigen_mt_row,
    normalize_toolace_row,
    normalize_xlam_row,
)

log = logging.getLogger(__name__)

STOPWORDS = frozenset(
    """about above after again against also among another anything around because been before
    being below between both cannot could does doing down during each either else ever every
    from further give have having here hers herself himself however into itself just know like
    make many more most much must myself near need only other ought ours ourselves over own
    please same shall should show some such tell than that their theirs them themselves then
    there these they this those through under until upon very want what when where which while
    whom whose with within without would your yours yourself yourselves find list using
    provide information details given based""".split()
)

_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _stem(tok: str) -> str:
    for suf in ("ing", "ies", "es", "ed", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def keywords(text: str, min_len: int) -> set[str]:
    text = _CAMEL.sub(" ", text).replace("_", " ").replace(".", " ").lower()
    return {_stem(t) for t in _WORD.findall(text) if len(t) >= min_len and t not in STOPWORDS}


def call_bucket(n: int) -> str:
    return "3+" if n >= 3 else str(n)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_sample(
    rows: list[dict[str, Any]], total: int, shares: dict[str, float], rng: random.Random
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample `total` rows with target shares per call-count bucket; shortfalls flow to other buckets."""
    by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in shares}
    for r in rows:
        by_bucket.setdefault(call_bucket(r["meta"]["n_calls"]), []).append(r)
    for b in by_bucket:
        rng.shuffle(by_bucket[b])
    want = {b: int(round(total * s)) for b, s in shares.items()}
    take = {b: min(want[b], len(by_bucket[b])) for b in shares}
    short = total - sum(take.values())
    for b in shares:  # redistribute in declared order
        if short <= 0:
            break
        extra = min(short, len(by_bucket[b]) - take[b])
        take[b] += extra
        short -= extra
    picked = [r for b in shares for r in by_bucket[b][: take[b]]]
    return picked, take


def sample_unrelated_tools(
    query: str, tool_pool: list[dict[str, Any]], lo: int, hi: int, min_len: int, rng: random.Random,
    stats: Counter, exclude_names: set[str], exclude_row: str | None, stat_prefix: str,
) -> list[dict[str, Any]] | None:
    """2-4 tools from other xLAM rows that share no keyword with the query (None if not found)."""
    q_kw = keywords(query, min_len)
    k = rng.randint(lo, hi)
    chosen: list[dict[str, Any]] = []
    names: set[str] = set()
    for _ in range(k * 25):
        if len(chosen) == k:
            break
        src = tool_pool[rng.randrange(len(tool_pool))]
        if src["id"] == exclude_row:
            continue
        tool = src["tools"][rng.randrange(len(src["tools"]))]
        fn = tool["function"]
        if fn["name"] in names or fn["name"] in exclude_names:
            continue
        t_kw = keywords(fn["name"], min_len) | keywords(fn["description"], min_len)
        if q_kw & t_kw:
            stats[f"{stat_prefix}_tool_rejected_keyword_overlap"] += 1
            continue
        chosen.append(tool)
        names.add(fn["name"])
    if len(chosen) < k:
        stats[f"{stat_prefix}_query_skipped_no_clean_tools"] += 1
        return None
    return chosen


def build_plain_answers(
    answers: list[dict[str, Any]], tool_pool: list[dict[str, Any]], n: int, cfg: dict[str, Any],
    rng: random.Random, stats: Counter,
) -> list[dict[str, Any]]:
    """oasst1 prompt + the base model's own answer, with 2-4 unrelated xLAM tools listed (v3)."""
    lo, hi = cfg["tools_per_example"]
    min_len = int(cfg["min_keyword_len"])
    out: list[dict[str, Any]] = []
    for a in answers:
        if len(out) >= n:
            break
        chosen = sample_unrelated_tools(a["prompt"], tool_pool, lo, hi, min_len, rng, stats, set(), None, "plain")
        if chosen is None:
            continue
        out.append({
            "id": f"plain-{a['id']}",
            "source": "oasst1-prompt+base-answer",
            "slice": "plain_answers",
            "messages": [{"role": "user", "content": a["prompt"]}, assistant_text_message(a["reply"])],
            "tools": chosen,
            "meta": {"n_calls": 0, "prompt_from": a["id"]},
        })
    return out


def build_negatives(
    candidates: list[dict[str, Any]], tool_pool: list[dict[str, Any]], n: int, cfg: dict[str, Any],
    rng: random.Random, stats: Counter,
) -> list[dict[str, Any]]:
    """Query from one xLAM row + 2-4 tools from unrelated rows; reply in plain text, no call.

    A candidate tool is rejected if its name or description shares a keyword with the query.
    """
    lo, hi = cfg["tools_per_example"]
    min_len = int(cfg["min_keyword_len"])
    templates = cfg["reply_templates"]
    out: list[dict[str, Any]] = []
    for row in candidates:
        if len(out) >= n:
            break
        query = row["messages"][0]["content"]
        own = {t["function"]["name"] for t in row["tools"]}
        chosen = sample_unrelated_tools(query, tool_pool, lo, hi, min_len, rng, stats, own, row["id"], "neg")
        if chosen is None:
            continue
        out.append(
            {
                "id": f"neg-{row['id']}",
                "source": "xlam-negative",
                "slice": "negatives",
                "messages": [
                    {"role": "user", "content": query},
                    assistant_text_message(templates[rng.randrange(len(templates))]),
                ],
                "tools": chosen,
                "meta": {"n_calls": 0, "query_from": row["id"]},
            }
        )
    return out


def _tool_text(tool: dict[str, Any]) -> str:
    fn = tool["function"]
    return fn["name"].replace("_", " ") + " " + fn["description"].replace(PY_HINT, "")


def build_hard_negatives(
    candidates: list[dict[str, Any]], n: int, cfg: dict[str, Any], rng: random.Random, stats: Counter,
) -> list[dict[str, Any]]:
    """xLAM query + the row's own tools minus every tool its answer calls; reply in text.

    A remaining tool that looks like a variant of a removed one (name ratio or description
    token_set_ratio at or above the thresholds) could still do the task, so the row is skipped.
    """
    from rapidfuzz import fuzz

    name_max = float(cfg["max_name_ratio"])
    desc_max = float(cfg["max_desc_token_set_ratio"])
    templates = cfg["reply_templates"]
    out: list[dict[str, Any]] = []
    for row in candidates:
        if len(out) >= n:
            break
        used = {c["function"]["name"] for c in row["messages"][1].get("tool_calls", [])}
        rest = [t for t in row["tools"] if t["function"]["name"] not in used]
        gone = [t for t in row["tools"] if t["function"]["name"] in used]
        if not rest:
            stats["hardneg_skipped_no_other_tools"] += 1
            continue
        if any(
            fuzz.ratio(a["function"]["name"].lower(), b["function"]["name"].lower()) >= name_max
            or fuzz.token_set_ratio(_tool_text(a), _tool_text(b)) >= desc_max
            for a in rest for b in gone
        ):
            stats["hardneg_skipped_similar_tool"] += 1
            continue
        out.append(
            {
                "id": f"hardneg-{row['id']}",
                "source": "xlam-hard-negative",
                "slice": "hard_negatives",
                "messages": [
                    {"role": "user", "content": row["messages"][0]["content"]},
                    assistant_text_message(templates[rng.randrange(len(templates))]),
                ],
                "tools": rest,
                "meta": {"n_calls": 0, "query_from": row["id"], "removed_tools": sorted(used)},
            }
        )
    return out


def slice_targets(cfg: dict[str, Any]) -> dict[str, int]:
    """Train-row targets per slice. toolace_multi counts conversations (expanded to steps later)."""
    mix = cfg["mix"]
    targets = {"calls": int(mix["xlam_calls"]), "negatives": int(mix["negatives"])}
    if int(mix.get("hard_negatives", 0)):
        targets["hard_negatives"] = int(mix["hard_negatives"])
    if cfg["sources"].get("toolace", {}).get("enabled"):
        targets["toolace_single"] = int(mix["toolace_single"])
        targets["toolace_multi"] = int(mix["toolace_multi"])
    if int(mix.get("plain_answers", 0)):
        targets["plain_answers"] = int(mix["plain_answers"])
    if cfg["sources"]["apigen_mt"].get("enabled"):
        targets["multi_turn"] = int(mix["multi_turn"])
    return targets


def val_split(targets: dict[str, int], val_total: int) -> dict[str, int]:
    """Proportional val counts per slice (largest remainder)."""
    total = sum(targets.values())
    raw = {s: val_total * t / total for s, t in targets.items()}
    out = {s: math.floor(v) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - out[s], reverse=True)[: val_total - sum(out.values())]:
        out[s] += 1
    return out


def build_pool() -> dict[str, Any]:
    """`make data`: normalize sources and write the oversampled pool."""
    cfg = load_config("data")
    rng = random.Random(cfg["seed"])
    stats: Counter = Counter()
    raw_dir = repo_path(cfg["paths"]["raw"])
    targets = slice_targets(cfg)
    vals = val_split(targets, int(cfg["mix"]["val"]))
    over = float(cfg["mix"]["oversample"])

    xsrc = cfg["sources"]["xlam"]
    xraw = json.loads((raw_dir / "xlam" / xsrc["file"]).read_text(encoding="utf-8"))
    stats["xlam_raw_rows"] = len(xraw)
    xrows = [r for r in (normalize_xlam_row(x, stats) for x in xraw) if r is not None]

    n_calls = math.ceil((targets["calls"] + vals["calls"]) * over)
    calls, bucket_counts = stratified_sample(xrows, n_calls, cfg["mix"]["call_count_shares"], rng)
    used = {r["id"] for r in calls}
    leftover = [r for r in xrows if r["id"] not in used]
    rng.shuffle(leftover)
    n_neg = math.ceil((targets["negatives"] + vals["negatives"]) * over)
    negatives = build_negatives(leftover, xrows, n_neg, cfg["negatives"], rng, stats)
    pool = calls + negatives

    if "hard_negatives" in targets:
        used |= {r["meta"]["query_from"] for r in negatives}
        rest = [r for r in leftover if r["id"] not in used]
        n_hard = math.ceil((targets["hard_negatives"] + vals["hard_negatives"]) * over)
        pool += build_hard_negatives(rest, n_hard, {**cfg["negatives"], **cfg["hard_negatives"]}, rng, stats)

    if "toolace_single" in targets:
        tsrc = cfg["sources"]["toolace"]
        traw = json.loads((raw_dir / "toolace" / tsrc["file"]).read_text(encoding="utf-8"))
        stats["toolace_raw_rows"] = len(traw)
        trows = [r for r in (normalize_toolace_row(x, i, stats) for i, x in enumerate(traw)) if r]
        for s in ("toolace_single", "toolace_multi"):
            part = [r for r in trows if r["slice"] == s]
            rng.shuffle(part)
            pool += part[: math.ceil((targets[s] + vals[s]) * over)]
    if "plain_answers" in targets:
        pa_path = repo_path(cfg["plain_answers"]["file"])
        answers = read_jsonl(pa_path)
        stats["plain_answers_available"] = len(answers)
        stats["plain_answers_sha256"] = sha256_file(pa_path)  # type: ignore[assignment]
        n_pa = math.ceil((targets["plain_answers"] + vals["plain_answers"]) * over)
        pool += build_plain_answers(answers, xrows, n_pa, cfg["negatives"], rng, stats)
    mt_rows: list[dict[str, Any]] = []
    if "multi_turn" in targets:
        msrc = cfg["sources"]["apigen_mt"]
        mraw = json.loads((raw_dir / "apigen_mt" / msrc["file"]).read_text(encoding="utf-8"))
        stats["mt_raw_rows"] = len(mraw)
        mt_all = [r for r in (normalize_apigen_mt_row(x, i, stats) for i, x in enumerate(mraw)) if r]
        rng.shuffle(mt_all)
        mt_rows = mt_all[: math.ceil((targets["multi_turn"] + vals["multi_turn"]) * over)]
        pool += mt_rows

    interim = repo_path(cfg["paths"]["interim"])
    write_jsonl(interim / "pool.jsonl", pool)
    info = {
        "pool_rows": len(pool),
        "slices": dict(Counter(r["slice"] for r in pool)),
        "call_buckets_sampled": bucket_counts,
        "targets_train": targets,
        "targets_val": vals,
        "normalize_stats": dict(stats),
    }
    (interim / "pool_stats.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("Pool: %s", info["slices"])
    return info


def add_system_prompt(rows: list[dict[str, Any]], text: str, share: float, rng: random.Random) -> int:
    """Prepend `text` as a system message to a random `share` of rows; rows that already start
    with a system message are left alone. Returns the number of rows changed."""
    n = 0
    for r in rows:
        if rng.random() >= share or (r["messages"] and r["messages"][0]["role"] == "system"):
            continue
        r["messages"] = [{"role": "system", "content": text}, *r["messages"]]
        n += 1
    return n


def finalize(kept: list[dict[str, Any]], decontam_summary: dict[str, Any]) -> dict[str, Any]:
    """Split val, trim to targets, write train/val and the manifest."""
    cfg = load_config("data")
    rng = random.Random(cfg["seed"])
    targets = slice_targets(cfg)
    vals = val_split(targets, int(cfg["mix"]["val"]))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    shortfalls = {}
    conversations: dict[str, dict[str, int]] = {}
    for s in targets:
        rows = sorted((r for r in kept if r["slice"] == s), key=lambda r: r["id"])
        rng.shuffle(rows)
        v = rows[: vals[s]]
        t = rows[vals[s] : vals[s] + targets[s]]
        if len(t) < targets[s]:
            shortfalls[s] = {"target": targets[s], "got": len(t)}
            log.warning("Slice %s short after decontamination: %d < %d", s, len(t), targets[s])
        if s == "toolace_multi":  # split by conversation first, so no conversation is in both
            conversations[s] = {"train": len(t), "val": len(v)}
            t = [x for r in t for x in expand_steps(r)]
            v = [x for r in v for x in expand_steps(r)]
        val += v
        train += t
    rng.shuffle(train)
    rng.shuffle(val)
    sp = cfg.get("system_prompt") or {}
    sys_rows = {"train": 0, "val": 0}
    if sp.get("text") and sp.get("share", 0) > 0:
        sp_rng = random.Random(f"{cfg['seed']}-system-prompt")  # own stream: the split above is unchanged
        sys_rows = {"train": add_system_prompt(train, sp["text"], float(sp["share"]), sp_rng),
                    "val": add_system_prompt(val, sp["text"], float(sp["share"]), sp_rng)}
    out = repo_path(cfg["paths"]["processed"])
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)

    pool_stats_path = repo_path(cfg["paths"]["interim"]) / "pool_stats.json"
    pool_stats = json.loads(pool_stats_path.read_text(encoding="utf-8")) if pool_stats_path.exists() else {}
    manifest = {
        "seed": cfg["seed"],
        "sources": {
            k: {kk: v.get(kk) for kk in ("repo_id", "revision", "license", "file", "enabled")}
            for k, v in cfg["sources"].items()
        },
        "row_counts": {
            "raw": {k: v for k, v in pool_stats.get("normalize_stats", {}).items() if k.endswith("raw_rows")},
            "normalize": pool_stats.get("normalize_stats", {}),
            "pool": pool_stats.get("slices", {}),
            "decontamination_removed": decontam_summary.get("removed_by_rule", {}),
            "after_decontamination": dict(Counter(r["slice"] for r in kept)),
            "train": dict(Counter(r["slice"] for r in train)),
            "val": dict(Counter(r["slice"] for r in val)),
            "conversations_before_step_split": conversations,
        },
        "negatives_share_train": round(sum(r["slice"] == "negatives" for r in train) / max(len(train), 1), 4),
        "no_call_share_train": round(
            sum(not r["messages"][-1].get("tool_calls") for r in train) / max(len(train), 1), 4),
        "shortfalls": shortfalls,
        "system_prompt": {
            "share": sp.get("share"),
            "sha256": hashlib.sha256(sp["text"].encode("utf-8")).hexdigest() if sp.get("text") else None,
            "rows": sys_rows,
            "rows_by_slice_train": dict(Counter(
                r["slice"] for r in train if r["messages"][0]["role"] == "system")),
        },
        "files": {
            "train.jsonl": {"rows": len(train), "sha256": sha256_file(out / "train.jsonl")},
            "val.jsonl": {"rows": len(val), "sha256": sha256_file(out / "val.jsonl")},
        },
        "decontamination": {k: v for k, v in decontam_summary.items() if k != "removed_examples"},
    }
    mpath = repo_path(cfg["paths"]["manifest"])
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
