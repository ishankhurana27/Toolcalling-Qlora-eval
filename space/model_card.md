---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
tags: [gguf, function-calling, tool-calling, mcp, qlora, llama.cpp]
datasets: [Salesforce/xlam-function-calling-60k, Team-ACE/ToolACE]
---

# Qwen3-1.7B tool-calling LoRA (v2): GGUF

4-bit GGUF files for the demo of
[Toolcalling-Qlora-eval](https://github.com/ishankhurana27/Toolcalling-Qlora-eval). That project
fine-tunes Qwen3-1.7B with QLoRA for function calling and measures it on BFCL against the base
model. Results, confidence intervals and the full recipe are in the repo.

**Demo:** [recorded side-by-side runs](https://huggingface.co/spaces/ishannnnn/toolcall-mcp-demo)
of both files driving an MCP server.

| File | What it is |
| --- | --- |
| `qwen3-1.7b-tle-v2-Q4_K_M.gguf` | Fine-tuned model (tuned_v2): LoRA merged into fp16, then quantized |
| `qwen3-1.7b-base-Q4_K_M.gguf` | Unmodified `Qwen/Qwen3-1.7B` (revision 70d244c), quantized the same way, for comparison |
| `*.manifest.json` | sha256, llama.cpp commit and source of each file |

Both files were converted with llama.cpp `b13326`. The reported benchmark numbers come from the
fp16 models, not from these 4-bit files.

## Prompt format

The model was trained and evaluated with BFCL's Qwen function-calling prompt, with thinking off.
Tools go in a `<tools>` block in the system turn, and calls come back as:

```
<tool_call>
{"name": "...", "arguments": {...}}
</tool_call>
```

Tool results go back as `<tool_response>` blocks in a user turn. Use a raw completion endpoint
(for example `llama-server` `/v1/completions`) together with the repo's `render_prompt`. The
repo's `tle mcp-ask` command does this against any MCP server.

## Known behaviour

When no tool fits the request, the fine-tuned model replies with
"None of the available tools can do this. ...", even for plain questions it could answer.
This comes from the fixed replies used for no-call examples in its training data. The demo
works around it by asking again without tools; see DECISIONS.md 35 in the repo.

## Licenses and attribution

- Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache-2.0.
- Training data:
  - [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
    (CC-BY-4.0, Salesforce)
  - [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) (Apache-2.0)
