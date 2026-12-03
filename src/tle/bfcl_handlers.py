"""BFCL handler subclasses. Import only after tle.bfcl.ensure_bfcl_env() (bfcl_eval reads
BFCL_PROJECT_ROOT at import); tle.bfcl_plugin.register() does that."""

from __future__ import annotations

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from overrides import override

EMPTY_THINK = "<think>\n\n</think>\n\n"


class QwenFCNoThinkHandler(QwenFCHandler):
    """QwenFCHandler with thinking disabled: the prompt ends with Qwen3's empty think block,
    as its chat template does for enable_thinking=False."""

    @override
    def _format_prompt(self, messages, function):
        return super()._format_prompt(messages, function) + EMPTY_THINK
