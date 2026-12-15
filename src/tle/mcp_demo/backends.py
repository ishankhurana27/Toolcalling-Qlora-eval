"""Text generation backends for the MCP agent. Each takes a fully rendered prompt string.

The agent renders the prompt itself (BFCL's QwenFC format, see tle.data.chat_format), so every
backend must use a raw completion endpoint, never a chat endpoint that would apply its own
chat template. Decoding is greedy, as in the BFCL eval.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable
from typing import Protocol

STOP = ["<|im_end|>", "<|endoftext|>"]


class Backend(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


class ScriptedBackend:
    """Returns canned outputs in order and records the prompts it was given (tests, offline demos)."""

    name = "scripted"

    def __init__(self, outputs: Iterable[str]):
        self._outputs = list(outputs)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._outputs:
            raise RuntimeError("ScriptedBackend ran out of outputs")
        return self._outputs.pop(0)


class OpenAICompletionsBackend:
    """Any OpenAI-compatible `/v1/completions` server: vLLM (`vllm serve`) or llama.cpp's llama-server."""

    def __init__(self, base_url: str, model: str, *, max_tokens: int = 512, timeout: float = 120.0,
                 api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.api_key = api_key
        self.name = f"completions:{model}"

    def generate(self, prompt: str) -> str:
        body = {"model": self.model, "prompt": prompt, "max_tokens": self.max_tokens,
                "temperature": 0.0, "stop": STOP}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/completions", data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (URL is user-configured)
            return json.loads(r.read())["choices"][0]["text"]


class LlamaCppBackend:
    """A local GGUF file through llama-cpp-python (CPU is enough for a 1.7B Q4 model)."""

    def __init__(self, model_path: str, *, n_ctx: int = 4096, max_tokens: int = 512,
                 n_threads: int | None = None):
        from llama_cpp import Llama  # optional dependency, only needed for this backend

        self._llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.max_tokens = max_tokens
        self.name = f"llama.cpp:{model_path}"

    def generate(self, prompt: str) -> str:
        out = self._llm.create_completion(prompt, max_tokens=self.max_tokens, temperature=0.0, stop=STOP)
        return out["choices"][0]["text"]
