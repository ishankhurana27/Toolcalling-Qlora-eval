"""tuned_v3 data: oasst1 prompt selection, plain_answers rows, MCP transfer decontamination."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter

from tle.data.build_sft import build_plain_answers, keywords
from tle.data.decontaminate import remove_transfer_overlap
from tle.data.distill import clean_reply, select_prompts
from tle.eval.vllm_server import vllm_serve_cmd

FLT = {"lang": "en", "min_chars": 15, "max_chars": 400, "max_toxicity": 0.3, "no_code_fence": True}


def _msg(mid, text, lang="en", parent=None, role="prompter", tox=0.0):
    r = {"message_id": mid, "text": text, "lang": lang, "role": role, "deleted": False, "detoxify": {"toxicity": tox}}
    if parent:
        r["parent_id"] = parent
    return r


def test_select_prompts(tmp_path):
    rows = [
        _msg("a", "What is the tallest mountain on Earth?"),
        _msg("b", "What is the tallest   mountain on earth?"),        # duplicate after normalizing
        _msg("c", "¿Cuál es la montaña más alta del mundo?", lang="es"),
        _msg("d", "Explain recursion to me please.", parent="a"),     # not a first turn
        _msg("e", "hi"),                                              # too short
        _msg("f", "Fix this:\n```py\nprint(1\n```"),                  # code fence
        _msg("g", "Write something mean about my neighbour now.", tox=0.9),
        _msg("h", "Give me three tips for learning the guitar."),
        _msg("i", "Sure, here you go.", role="assistant"),
    ]
    p = tmp_path / "m.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    got = select_prompts(p, FLT, seed=42)
    assert sorted(x["id"] for x in got) == ["oasst-a", "oasst-h"]
    assert select_prompts(p, FLT, seed=42) == got  # deterministic


def test_clean_reply():
    assert clean_reply("  Canberra is the capital.\n") == "Canberra is the capital."
    assert clean_reply("<tool_call>{}</tool_call>") is None
    assert clean_reply("<think>hmm</think> x") is None
    assert clean_reply("   ") is None


def test_build_plain_answers_tools_are_unrelated():
    def tool(row, name, desc):
        return {"id": row, "tools": [{"type": "function", "function": {"name": name, "description": desc,
                                                                      "parameters": {"type": "dict", "properties": {}}}}]}
    pool = [tool("r1", "get_weather", "Weather forecast for a city"),
            tool("r2", "stock_price", "Latest stock price for a ticker"),
            tool("r3", "mountain_height", "Height of a mountain"),
            tool("r4", "translate_text", "Translate text between languages"),
            tool("r5", "currency_rates", "Exchange rates for currencies")]
    answers = [{"id": "oasst-a", "prompt": "What is the tallest mountain on Earth?", "reply": "Mount Everest."}]
    cfg = {"tools_per_example": [2, 4], "min_keyword_len": 4}
    rows = build_plain_answers(answers, pool, 5, cfg, random.Random(0), Counter())
    assert len(rows) == 1
    r = rows[0]
    assert r["slice"] == "plain_answers" and r["meta"]["n_calls"] == 0
    assert r["messages"][-1]["content"] == "Mount Everest." and not r["messages"][-1].get("tool_calls")
    names = {t["function"]["name"] for t in r["tools"]}
    assert "mountain_height" not in names and 2 <= len(names) <= 4
    q = keywords(answers[0]["prompt"], 4)
    assert all(not (q & keywords(t["function"]["description"], 4)) for t in r["tools"])


def test_remove_transfer_overlap():
    rows = [{"id": "1", "messages": [{"role": "user", "content": "how many pounds is 5 kg"}], "tools": []},
            {"id": "2", "messages": [{"role": "user", "content": "Find the weather in Paris"}], "tools": []}]
    kept, info = remove_transfer_overlap(rows, ["How many pounds is 5 kg?"], 80)
    assert [r["id"] for r in kept] == ["2"] and info["removed"] == 1


def test_vllm_revision_pin():
    cmd = vllm_serve_cmd("Qwen/Qwen3-1.7B", dtype="float16", max_model_len=4096, port=1,
                         gpu_memory_utilization=0.9, num_gpus=1, revision="abc")
    assert cmd[3:7] == ["--revision", "abc", "--tokenizer-revision", "abc"]
    assert "--revision" not in vllm_serve_cmd("m", dtype="float16", max_model_len=1, port=1,
                                              gpu_memory_utilization=0.9, num_gpus=1)
