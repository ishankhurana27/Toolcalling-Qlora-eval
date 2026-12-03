"""Prompt formatting that matches BFCL's QwenFCHandler exactly.

BFCL does not use the HF chat template for `Qwen/Qwen3-4B-Instruct-2507-FC`. It builds the
prompt string itself in `bfcl_eval/model_handler/local_inference/qwen_fc.py::_format_prompt`
and sends it to vLLM's completions endpoint. Training text must therefore be built with the
same string logic, or the tuned model sees a different format at eval time.

`render_prompt` is a line-by-line port of that method (including its quirks: e.g. a repeated
identical tool call is not preceded by a newline because BFCL compares calls by equality).
tests/test_format_parity.py asserts string equality against the installed handler.

Training rows use OpenAI-style wrappers (`{"type": "function", "function": {...}}` for tools,
`{"type": "function", "function": {"name", "arguments"}}` for calls). The wrapper is removed
before rendering, so the tool block holds exactly the BFCL-style dict BFCL itself would dump.
"""

from __future__ import annotations

import json
from typing import Any

PY_HINT = " Note that the provided function is in Python 3 syntax."

TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    'within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, '
    '"arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
)
GEN_PROMPT = "<|im_start|>assistant\n"
# Qwen3's chat template adds this after GEN_PROMPT when enable_thinking=False. Used for the
# hybrid Qwen3-1.7B (BFCL key `Qwen/Qwen3-1.7B-FC-nothink`, see tle.bfcl_plugin).
EMPTY_THINK = "<think>\n\n</think>\n\n"


def unwrap_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """OpenAI-style {"type": "function", "function": {...}} -> the inner BFCL-style dict."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool["function"]
    return tool


def _last_query_index(messages: list[dict[str, Any]]) -> int:
    last_query_index = len(messages) - 1
    for offset, message in enumerate(reversed(messages)):
        idx = len(messages) - 1 - offset
        if (
            message["role"] == "user"
            and type(message["content"]) is str
            and not (
                message["content"].startswith("<tool_response>")
                and message["content"].endswith("</tool_response>")
            )
        ):
            last_query_index = idx
            break
    return last_query_index


def render_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    training: bool = False,
    no_think: bool = False,
) -> str:
    """Port of QwenFCHandler._format_prompt.

    training=False, add_generation_prompt=True reproduces BFCL byte-for-byte.
    training=True renders the final assistant message as history (no empty <think> block,
    which BFCL's template would add to a trailing assistant turn); Qwen3-Instruct-2507 never
    emits <think>, and at eval time the model's turn starts right after GEN_PROMPT.
    no_think=True appends EMPTY_THINK to the generation prompt (QwenFCNoThinkHandler).
    """
    function = [unwrap_tool(t) for t in tools]
    formatted_prompt = ""

    if len(function) > 0:
        formatted_prompt += "<|im_start|>system\n"
        if messages[0]["role"] == "system":
            formatted_prompt += messages[0]["content"] + "\n\n"
        formatted_prompt += TOOLS_HEADER
        for tool in function:
            formatted_prompt += f"\n{json.dumps(tool)}"
        formatted_prompt += TOOLS_FOOTER
    else:
        if messages[0]["role"] == "system":
            formatted_prompt += f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"

    last_query_index = _last_query_index(messages)

    for idx, message in enumerate(messages):
        role = message["role"]
        content = message["content"]

        if role == "user" or (role == "system" and idx != 0):
            formatted_prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"

        elif role == "assistant":
            reasoning_content = ""
            if "reasoning_content" in message and message["reasoning_content"]:
                reasoning_content = message["reasoning_content"]
            elif "</think>" in content:
                parts = content.split("</think>")
                reasoning_content = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = parts[-1].lstrip("\n")

            is_last = idx == len(messages) - 1 and not training
            if idx > last_query_index and (is_last or reasoning_content):
                formatted_prompt += (
                    f"<|im_start|>{role}\n<think>\n"
                    + reasoning_content.strip("\n")
                    + "\n</think>\n\n"
                    + content.lstrip("\n")
                )
            else:
                formatted_prompt += f"<|im_start|>{role}\n{content}"

            if "tool_calls" in message:
                for tool_call in message["tool_calls"]:
                    # BFCL compares by equality, not position (quirk kept on purpose).
                    if (tool_call == message["tool_calls"][0] and content) or tool_call != message[
                        "tool_calls"
                    ][0]:
                        formatted_prompt += "\n"
                    if "function" in tool_call:
                        tool_call = tool_call["function"]
                    formatted_prompt += '<tool_call>\n{"name": "'
                    formatted_prompt += tool_call["name"]
                    formatted_prompt += '", "arguments": '
                    if isinstance(tool_call["arguments"], str):
                        formatted_prompt += tool_call["arguments"]
                    else:
                        formatted_prompt += json.dumps(tool_call["arguments"])
                    formatted_prompt += "}\n</tool_call>"

            formatted_prompt += "<|im_end|>\n"

        elif role == "tool":
            prev_role = messages[idx - 1]["role"] if idx > 0 else None
            next_role = messages[idx + 1]["role"] if idx < len(messages) - 1 else None
            if idx == 0 or prev_role != "tool":
                formatted_prompt += "<|im_start|>user"
            formatted_prompt += f"\n<tool_response>\n{content}\n</tool_response>"
            if idx == len(messages) - 1 or next_role != "tool":
                formatted_prompt += "<|im_end|>\n"

    if add_generation_prompt:
        formatted_prompt += GEN_PROMPT + (EMPTY_THINK if no_think else "")
    return formatted_prompt


def render_training_text(row: dict[str, Any], *, no_think: bool = False) -> str:
    """Full training string for a normalized row {"messages": [...], "tools": [...]}.

    For a row whose last message is the assistant target, this equals
    BFCL_prompt(messages[:-1]) + <assistant body> + "<|im_end|>\\n".

    no_think=True: the eval prompt ends with GEN_PROMPT + EMPTY_THINK. BFCL's own rendering of
    a trailing assistant turn already emits exactly that block, so the target is rendered
    with training=False.
    """
    return render_prompt(row["messages"], row["tools"], add_generation_prompt=False,
                         training=not no_think)


def assistant_tool_call_message(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Assistant message carrying tool calls, in the shape BFCL keeps in its chat history."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ],
    }


def assistant_text_message(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}
