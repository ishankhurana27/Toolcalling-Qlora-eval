"""Normalize public function-calling data to one schema.

Row schema (one JSON object per line):
    {
      "id": "xlam-123",
      "source": "xlam" | "xlam-negative" | "apigen-mt",
      "slice": "calls" | "negatives" | "multi_turn",
      "messages": [{"role": "user", "content": "..."},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"type": "function", "function": {"name": "...", "arguments": {...}}}]}],
      "tools": [{"type": "function", "function": {"name", "description", "parameters"}}],
      "meta": {"n_calls": 2}
    }

Tool definitions use the OpenAI-style wrapper. The schema inside the wrapper uses BFCL's
Python dialect (top-level "dict", "float", "any", ...) and the BFCL Python hint is appended
to every description, so the rendered tool block matches what BFCL sends at eval time.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from typing import Any

from tle.data.chat_format import PY_HINT, assistant_text_message, assistant_tool_call_message

log = logging.getLogger(__name__)

_SCALARS = {
    "str": "string", "string": "string", "text": "string",
    "int": "integer", "integer": "integer", "long": "integer",
    "float": "float", "number": "float", "double": "float", "decimal": "float",
    "bool": "boolean", "boolean": "boolean",
    "any": "any", "object": "dict", "dict": "dict", "mapping": "dict", "json": "dict",
    "list": "array", "array": "array", "tuple": "tuple", "set": "array", "sequence": "array",
}

_OPTIONAL_SUFFIX = re.compile(r",\s*optional\s*$", re.IGNORECASE)
_GENERIC = re.compile(r"^(\w+)\s*\[(.*)\]$", re.DOTALL)


def parse_type(type_str: Any, stats: Counter | None = None) -> tuple[dict[str, Any], bool]:
    """Map an xLAM / Python-ish type string to a BFCL-dialect schema. Returns (schema, optional)."""
    if not isinstance(type_str, str) or not type_str.strip():
        if stats is not None:
            stats["type_missing"] += 1
        return {"type": "any"}, False
    s = type_str.strip()
    optional = False
    if _OPTIONAL_SUFFIX.search(s):
        optional, s = True, _OPTIONAL_SUFFIX.sub("", s).strip()
    m = _GENERIC.match(s)
    if m:
        outer, inner = m.group(1).lower(), m.group(2).strip()
        if outer == "optional":
            schema, _ = parse_type(inner, stats)
            return schema, True
        if outer == "union":
            parts = [p.strip() for p in _split_top_level(inner)]
            non_none = [p for p in parts if p.lower() not in {"none", "nonetype"}]
            if len(non_none) < len(parts):
                optional = True
            if len(non_none) == 1:
                schema, _ = parse_type(non_none[0], stats)
                return schema, optional
            return {"type": "any"}, optional
        if outer in {"list", "set", "sequence", "tuple"}:
            items_schema, _ = parse_type(_split_top_level(inner)[0], stats)
            t = "tuple" if outer == "tuple" else "array"
            return {"type": t, "items": items_schema}, optional
        if outer in {"dict", "mapping"}:
            return {"type": "dict"}, optional
        if stats is not None:
            stats[f"type_unknown_generic:{outer}"] += 1
        return {"type": "any"}, optional
    key = s.lower()
    if key in _SCALARS:
        return {"type": _SCALARS[key]}, optional
    if stats is not None:
        stats["type_unknown"] += 1
    return {"type": "any"}, optional


def _split_top_level(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p for p in (x.strip() for x in parts) if p]


def _jsonschema_to_bfcl(schema: dict[str, Any]) -> dict[str, Any]:
    """JSON-schema dialect -> BFCL Python dialect (object->dict, number->float), recursively."""
    out = dict(schema)
    t = out.get("type")
    if t == "object":
        out["type"] = "dict"
    elif t == "number":
        out["type"] = "float"
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: _jsonschema_to_bfcl(v) for k, v in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = _jsonschema_to_bfcl(out["items"])
    return out


def convert_tool(tool: dict[str, Any], stats: Counter | None = None) -> dict[str, Any]:
    """xLAM-style or JSON-schema-style tool -> OpenAI wrapper around a BFCL-style dict."""
    name = tool["name"]
    desc = (tool.get("description") or "").strip()
    params = tool.get("parameters") or {}
    # JSON-schema style only when "type" is the string "object"/"dict". In xLAM style the keys are
    # parameter names, so a parameter literally called "type" maps to a dict here (seen in xLAM-60k).
    ptype = params.get("type") if isinstance(params, dict) else None
    if isinstance(ptype, str) and ptype in {"object", "dict"} and isinstance(params.get("properties"), dict):
        bfcl_params = _jsonschema_to_bfcl(params)
        bfcl_params.setdefault("required", [])
    else:
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, pspec in (params or {}).items():
            pspec = pspec if isinstance(pspec, dict) else {}
            schema, optional = parse_type(pspec.get("type"), stats)
            prop: dict[str, Any] = {**schema, "description": (pspec.get("description") or "").strip()}
            if "default" in pspec:
                optional = True
                if pspec["default"] is not None and pspec["default"] != "":
                    prop["default"] = pspec["default"]
            properties[pname] = prop
            if not optional:
                required.append(pname)
        bfcl_params = {"type": "dict", "properties": properties, "required": required}
    return {
        "type": "function",
        "function": {"name": name, "description": desc + PY_HINT, "parameters": bfcl_params},
    }


def _loads_maybe(x: Any) -> Any:
    return json.loads(x) if isinstance(x, str) else x


def normalize_xlam_row(raw: dict[str, Any], stats: Counter) -> dict[str, Any] | None:
    """One xLAM-60k row -> normalized row, or None (reason counted in stats)."""
    try:
        tools_raw = _loads_maybe(raw["tools"])
        answers = _loads_maybe(raw["answers"])
    except (KeyError, json.JSONDecodeError):
        stats["xlam_reject_unparseable"] += 1
        return None
    query = (raw.get("query") or "").strip()
    if not query or not isinstance(tools_raw, list) or not tools_raw:
        stats["xlam_reject_empty"] += 1
        return None
    if not isinstance(answers, list) or not answers:
        stats["xlam_reject_no_answer"] += 1
        return None
    names = [t.get("name") for t in tools_raw if isinstance(t, dict)]
    if len(names) != len(set(names)) or None in names:
        stats["xlam_reject_dup_tool_names"] += 1
        return None
    tools = [convert_tool(t, stats) for t in tools_raw]
    props = {t["function"]["name"]: set(t["function"]["parameters"].get("properties", {})) for t in tools}
    calls = []
    for a in answers:
        if not isinstance(a, dict) or a.get("name") not in props:
            stats["xlam_reject_call_not_in_tools"] += 1
            return None
        args = _loads_maybe(a.get("arguments", {})) or {}
        if not isinstance(args, dict) or not set(args) <= props[a["name"]]:
            stats["xlam_reject_arg_not_in_schema"] += 1
            return None
        calls.append({"name": a["name"], "arguments": args})
    stats["xlam_ok"] += 1
    return {
        "id": f"xlam-{raw.get('id', '')}",
        "source": "xlam",
        "slice": "calls",
        "messages": [{"role": "user", "content": query}, assistant_tool_call_message(calls)],
        "tools": tools,
        "meta": {"n_calls": len(calls)},
    }


_SHAREGPT_ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}


def normalize_apigen_mt_row(raw: dict[str, Any], idx: int, stats: Counter) -> dict[str, Any] | None:
    """APIGen-MT-5k (ShareGPT-like) -> normalized multi-turn row.

    Format per the dataset card: conversations[{from: human|gpt|function_call|observation, value}],
    system (domain policy), tools (JSON string). Consecutive function_call entries become one
    assistant message with several tool_calls. Unverified against the real file until the
    first download (gated); unknown shapes are rejected and counted, never guessed.
    """
    try:
        tools_raw = _loads_maybe(raw.get("tools", "[]"))
    except json.JSONDecodeError:
        stats["mt_reject_tools_unparseable"] += 1
        return None
    if not isinstance(tools_raw, list) or not tools_raw:
        stats["mt_reject_no_tools"] += 1
        return None
    tools_raw = [t.get("function", t) if isinstance(t, dict) else t for t in tools_raw]
    if not all(isinstance(t, dict) and "name" in t for t in tools_raw):
        stats["mt_reject_tool_shape"] += 1
        return None
    tools = [convert_tool(t, stats) for t in tools_raw]
    messages: list[dict[str, Any]] = []
    if raw.get("system"):
        messages.append({"role": "system", "content": str(raw["system"]).strip()})
    pending_calls: list[dict[str, Any]] = []

    def flush() -> None:
        if pending_calls:
            messages.append(assistant_tool_call_message(list(pending_calls)))
            pending_calls.clear()

    for turn in raw.get("conversations", []):
        frm, val = turn.get("from"), turn.get("value", "")
        if frm == "function_call":
            try:
                call = _loads_maybe(val)
            except json.JSONDecodeError:
                stats["mt_reject_call_unparseable"] += 1
                return None
            if not isinstance(call, dict) or "name" not in call:
                stats["mt_reject_call_shape"] += 1
                return None
            pending_calls.append({"name": call["name"], "arguments": _loads_maybe(call.get("arguments", {})) or {}})
            continue
        flush()
        if frm == "observation":
            messages.append({"role": "tool", "content": val if isinstance(val, str) else json.dumps(val)})
        elif frm in _SHAREGPT_ROLE:
            role = _SHAREGPT_ROLE[frm]
            messages.append({"role": role, "content": val} if role == "user" else assistant_text_message(val))
        else:
            stats[f"mt_reject_unknown_role:{frm}"] += 1
            return None
    flush()
    if not any(m["role"] == "assistant" for m in messages) or messages[-1]["role"] != "assistant":
        stats["mt_reject_no_final_assistant"] += 1
        return None
    stats["mt_ok"] += 1
    n_calls = sum(len(m.get("tool_calls", [])) for m in messages)
    return {
        "id": f"apigenmt-{idx}",
        "source": "apigen-mt",
        "slice": "multi_turn",
        "messages": messages,
        "tools": tools,
        "meta": {"n_calls": n_calls},
    }


def user_queries(row: dict[str, Any]) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user" and isinstance(m["content"], str)]


def tool_names(row: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] if "function" in t else t["name"] for t in row["tools"]]


# ---------------- ToolACE (Team-ACE/ToolACE, Apache-2.0) ----------------

TOOLACE_TOOLS_MARKER = "Here is a list of functions in JSON format that you can invoke:\n"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_]")


def safe_tool_name(name: str) -> str:
    """ToolACE names may contain spaces/dots ("Market Trends API"); calls must parse as Python."""
    out = _SAFE_NAME.sub("_", name.strip())
    return out if out and not out[0].isdigit() else f"f_{out}"


def parse_toolace_calls(text: str, name_map: dict[str, str]) -> list[dict[str, Any]] | None:
    """'[f(a=1), Market Trends API(x="y")]' -> [{"name", "arguments"}], or None if not a call list.

    Original names are rewritten to their safe form in one regex pass (longest first) so the
    string parses as a Python list of calls. Only keyword arguments with literal values pass.
    """
    import ast

    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    if name_map:
        alts = "|".join(re.escape(n) for n in sorted(name_map, key=len, reverse=True))
        s = re.sub(rf"(?<![\w.])({alts})(?=\s*\()", lambda m: name_map[m.group(1)], s)
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.List) or not node.elts:
        return None
    calls = []
    for el in node.elts:
        if not isinstance(el, ast.Call) or el.args:
            return None
        name = ast.unparse(el.func)
        args = {}
        for kw in el.keywords:
            if kw.arg is None:
                return None
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                return None
        calls.append({"name": name, "arguments": args})
    return calls


def normalize_toolace_row(raw: dict[str, Any], idx: int, stats: Counter) -> dict[str, Any] | None:
    """One ToolACE conversation -> normalized row (whole conversation; split into steps later).

    Tools come from the JSON list in the system prompt (rows with ToolACE's other prompt layout
    are rejected). ToolACE's own system instructions are dropped: BFCL sends none. Assistant
    turns are either a Python-style call list or plain text.
    """
    system = raw.get("system") or ""
    if TOOLACE_TOOLS_MARKER not in system:
        stats["toolace_reject_other_prompt_format"] += 1
        return None
    try:
        tools_raw, _ = json.JSONDecoder().raw_decode(system.split(TOOLACE_TOOLS_MARKER, 1)[1].strip())
    except json.JSONDecodeError:
        stats["toolace_reject_tools_unparseable"] += 1
        return None
    if not isinstance(tools_raw, list) or not tools_raw or not all(
        isinstance(t, dict) and isinstance(t.get("name"), str) for t in tools_raw
    ):
        stats["toolace_reject_no_tools"] += 1
        return None
    name_map = {t["name"]: safe_tool_name(t["name"]) for t in tools_raw}
    if len(set(name_map.values())) != len(tools_raw):
        stats["toolace_reject_dup_tool_names"] += 1
        return None
    tools = [convert_tool({**t, "name": name_map[t["name"]]}, stats) for t in tools_raw]
    props = {t["function"]["name"]: set(t["function"]["parameters"].get("properties", {})) for t in tools}

    messages: list[dict[str, Any]] = []
    for turn in raw.get("conversations", []):
        frm, val = turn.get("from"), turn.get("value")
        if not isinstance(val, str) or not val.strip():
            stats["toolace_reject_empty_turn"] += 1
            return None
        if frm == "user":
            messages.append({"role": "user", "content": val.strip()})
        elif frm == "tool":
            if not messages or messages[-1]["role"] not in {"assistant", "tool"} or not (
                messages[-1]["role"] == "tool" or messages[-1].get("tool_calls")
            ):
                stats["toolace_reject_tool_without_call"] += 1
                return None
            messages.append({"role": "tool", "content": val.strip()})
        elif frm == "assistant":
            calls = parse_toolace_calls(val, name_map)
            if calls is None:
                if val.strip().startswith("[") and "(" in val:
                    stats["toolace_reject_call_unparseable"] += 1
                    return None
                messages.append(assistant_text_message(val.strip()))
                continue
            for c in calls:
                if c["name"] not in props:
                    stats["toolace_reject_call_not_in_tools"] += 1
                    return None
                if not set(c["arguments"]) <= props[c["name"]]:
                    stats["toolace_reject_arg_not_in_schema"] += 1
                    return None
            messages.append(assistant_tool_call_message(calls))
        else:
            stats[f"toolace_reject_role:{frm}"] += 1
            return None
    if not messages or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        stats["toolace_reject_shape"] += 1
        return None
    n_asst = sum(m["role"] == "assistant" for m in messages)
    stats["toolace_ok"] += 1
    return {
        "id": f"toolace-{idx}",
        "source": "toolace",
        "slice": "toolace_single" if n_asst == 1 else "toolace_multi",
        "messages": messages,
        "tools": tools,
        "meta": {
            "n_calls": sum(len(m.get("tool_calls", [])) for m in messages),
            "n_assistant": n_asst,
            "has_tool_results": any(m["role"] == "tool" for m in messages),
        },
    }


def expand_steps(row: dict[str, Any]) -> list[dict[str, Any]]:
    """A conversation with k assistant turns -> k rows, each ending at one assistant turn.

    The training loss covers only the final assistant turn of a row (it alone gets the empty
    think block that response masking keys on, as in BFCL's prompt at each step), so every
    assistant turn becomes a target exactly once, with the history BFCL would show.
    """
    out = []
    for i, m in enumerate(row["messages"]):
        if m["role"] != "assistant":
            continue
        out.append({**row, "id": f"{row['id']}-s{len(out)}", "messages": row["messages"][: i + 1],
                    "meta": {**row["meta"], "step": len(out), "conversation": row["id"]}})
    return out
