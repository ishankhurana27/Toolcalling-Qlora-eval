---
title: Tool-calling LoRA + MCP demo
emoji: 🛠️
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Recorded runs of a 1.7B tool-calling fine-tune driving MCP tools
---

# Tool-calling LoRA + MCP demo (recorded)

Base Qwen3-1.7B and the same model after a QLoRA fine-tune for function calling, side by side,
both driving our own MCP server (`tle-demo-tools`). Every scenario was fixed before recording and
every run is shown, failures included. The page reads `traces.json`, written by
`scripts/record_demo.py`; nothing in it is typed by hand.

- Code, training recipe and BFCL results: https://github.com/ishankhurana27/Toolcalling-Qlora-eval
- Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
- To try your own questions, run the live app (Docker, `space/` in the repo) on your machine.
