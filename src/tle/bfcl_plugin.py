"""Extra BFCL model keys for this project.

bfcl-eval has no plugin API. Every BFCL module imports the same `MODEL_CONFIG_MAPPING`
dict object, so adding an entry before BFCL's CLI runs makes the key usable for both
`generate` and `evaluate`. Our CLI entry point (`python -m tle.bfcl_entry`) and
`tle.bfcl.bfcl()` both call `register()`.

`Qwen/Qwen3-1.7B-FC-nothink` is BFCL's `Qwen/Qwen3-1.7B-FC` with thinking disabled, as
SPEC's headroom rule requires ("FC variant, thinking disabled"). BFCL's QwenFCHandler ends
every prompt with `<|im_start|>assistant\\n`, so the hybrid Qwen3-1.7B would think. Our
subclass appends the empty think block that Qwen3's own chat template adds for
`enable_thinking=False`. Nothing else changes: the same weights, decoding and scoring.
Key names must not contain "_" (BFCL maps result folder names back by replacing "_" with "/").
"""

from __future__ import annotations

import dataclasses

NOTHINK_SUFFIX = "-nothink"
EMPTY_THINK = "<think>\n\n</think>\n\n"

_BASES = ("Qwen/Qwen3-1.7B-FC",)


def register() -> list[str]:
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    from tle.bfcl_handlers import EMPTY_THINK as HANDLER_EMPTY_THINK
    from tle.bfcl_handlers import QwenFCNoThinkHandler

    assert HANDLER_EMPTY_THINK == EMPTY_THINK
    added = []
    for base_key in _BASES:
        key = base_key + NOTHINK_SUFFIX
        if key in MODEL_CONFIG_MAPPING:
            continue
        base = MODEL_CONFIG_MAPPING[base_key]
        MODEL_CONFIG_MAPPING[key] = dataclasses.replace(
            base, display_name=base.display_name.replace("(FC)", "(FC, no thinking)"),
            model_handler=QwenFCNoThinkHandler,
        )
        added.append(key)
    return added
