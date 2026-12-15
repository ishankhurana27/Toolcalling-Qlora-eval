---
title: Tool-calling LoRA + MCP demo
emoji: 🛠️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: A 1.7B model fine-tuned for tool calling, driving MCP tools
---

# Tool-calling LoRA + MCP demo

Base Qwen3-1.7B and the same model after a QLoRA fine-tune for function calling, side by side.
Both connect to our own MCP server (`tle-demo-tools`), read its tools, decide which to call and
answer from the results.

- Code, training data recipe and BFCL results: https://github.com/ishankhurana27/Toolcalling-Qlora-eval
- The models run as 4-bit GGUF files with llama.cpp on CPU. This page is a demo, not a benchmark.
- Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
