# Results

_Headline pending: needs full `tuned` and `api` runs with costs. Models with results so far: base, tuned, tuned_v2._

### Main results

| Model | Single-turn call acc. [95% CI] | Irrelevance | Relevance | Multi-turn task success | Cost / 1K cases | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 75.3% [73.3, 77.1] | 80.9% [78.6, 83.1] | 81.2% [62.5, 100.0] | 7.5% [4.0, 11.5] | n/a | 1.03s / 3.09s |
| Qwen3-1.7B + LoRA (tuned) | 76.5% [74.8, 78.3] | 50.2% [47.4, 53.1] | 100.0% [100.0, 100.0] | 0.5% [0.0, 1.5] | n/a | 1.34s / 3.58s |
| Qwen3-1.7B + LoRA v2 (tuned_v2) | 78.4% [76.7, 80.0] | 74.1% [71.5, 76.5] | 81.2% [62.5, 100.0] | 9.0% [5.0, 13.5] | n/a | 0.93s / 2.90s |

Accuracy is case-weighted over BFCL categories (we never use BFCL's `Overall Acc`, which counts unevaluated categories as 0). Brackets are 95% bootstrap CIs over cases (1,000 resamples, seed 42).

| Model | Function selection | Argument acc. | Steps/task (passed) | Steps/task (failed) | Steps / GT calls | Throughput (req/s @16) | Inference errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 92.0% | 81.9% | 7.87 | 8.03 | 1.48 | 3.64 | 1 |
| Qwen3-1.7B + LoRA (tuned) | 96.0% | 79.7% | 10.00 | 21.00 | 4.20 | 3.22 | 2 |
| Qwen3-1.7B + LoRA v2 (tuned_v2) | 95.0% | 82.5% | 8.22 | 7.66 | 1.42 | 4.09 | 0 |

### Figures

![Accuracy vs cost](figures/accuracy_vs_cost.png)

![Per-category accuracy](figures/per_category.png)

![Failure breakdown](figures/failure_breakdown.png)

![Fixed vs regressed](figures/fixed_vs_regressed.png)

### Cost

| Model | Cases | Basis | Total | Per 1K cases |
| --- | ---: | --- | ---: | ---: |
| Qwen3-1.7B (base) | n/a | n/a | n/a | n/a |
| Qwen3-1.7B + LoRA (tuned) | n/a | n/a | n/a | n/a |
| Qwen3-1.7B + LoRA v2 (tuned_v2) | n/a | n/a | n/a | n/a |

### Failure breakdown

| Label | Qwen3-1.7B (base) | Qwen3-1.7B + LoRA (tuned) | Qwen3-1.7B + LoRA v2 (tuned_v2) |
| --- | ---: | ---: | ---: |
| `no_call` | 82 (8%) | 12 (1%) | 34 (3%) |
| `spurious_call` | 215 (22%) | 560 (43%) | 291 (30%) |
| `wrong_function` | 115 (12%) | 44 (3%) | 86 (9%) |
| `hallucinated_function` | 3 (0%) | 1 (0%) | 3 (0%) |
| `wrong_call_count` | 60 (6%) | 41 (3%) | 43 (4%) |
| `missing_required_arg` | 52 (5%) | 49 (4%) | 78 (8%) |
| `hallucinated_arg` | 8 (1%) | 5 (0%) | 12 (1%) |
| `wrong_arg_type` | 5 (1%) | 7 (1%) | 9 (1%) |
| `wrong_arg_value` | 427 (43%) | 398 (30%) | 418 (42%) |
| `loop` | 0 (0%) | 190 (14%) | 0 (0%) |
| `premature_stop` | 14 (1%) | 1 (0%) | 8 (1%) |
| `state_mismatch` | 2 (0%) | 1 (0%) | 2 (0%) |
| `other` | 1 (0%) | 2 (0%) | 0 (0%) |
| **total failed** | 984 | 1311 | 984 |

Examples for the top labels: [failure_samples.md](failure_samples.md).

### tuned vs base: fixed and regressed cases

| Category | Regressed (base ✓, tuned ✗) | Fixed (base ✗, tuned ✓) | Net |
| --- | ---: | ---: | ---: |
| `live_irrelevance` | 288 | 8 | -280 |
| `live_multiple` | 94 | 93 | -1 |
| `irrelevance` | 68 | 3 | -65 |
| `simple_python` | 21 | 12 | -9 |
| `multi_turn_base` | 14 | 0 | -14 |
| `parallel_multiple` | 11 | 25 | +14 |
| `multiple` | 9 | 8 | -1 |
| `live_simple` | 9 | 24 | +15 |
| `parallel` | 6 | 20 | +14 |
| `live_parallel` | 3 | 1 | -2 |
| `live_parallel_multiple` | 3 | 2 | -1 |
| `live_relevance` | 0 | 3 | +3 |

### tuned_v2 vs base: fixed and regressed cases

| Category | Regressed (base ✓, tuned_v2 ✗) | Fixed (base ✗, tuned_v2 ✓) | Net |
| --- | ---: | ---: | ---: |
| `live_irrelevance` | 90 | 21 | -69 |
| `live_multiple` | 77 | 97 | +20 |
| `irrelevance` | 15 | 8 | -7 |
| `live_simple` | 13 | 31 | +18 |
| `simple_python` | 9 | 14 | +5 |
| `parallel_multiple` | 8 | 26 | +18 |
| `parallel` | 7 | 18 | +11 |
| `multiple` | 6 | 7 | +1 |
| `multi_turn_base` | 5 | 8 | +3 |
| `live_parallel_multiple` | 3 | 2 | -1 |
| `live_parallel` | 1 | 2 | +1 |
| `live_relevance` | 1 | 1 | +0 |

### Multi-turn variance

| Model | multi_turn_base: run 1 / run 2 … |
| --- | --- |
| Qwen3-1.7B + LoRA (tuned) | 0.5% / 0.5% |
| Qwen3-1.7B + LoRA v2 (tuned_v2) | 9.0% / 9.0% |

**Analysis warnings**

- base: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)
- tuned: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)
- tuned_v2: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)
- training cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)

## MCP transfer test

Run `20261219_mcp_transfer_abb016b`: 100 tasks from `configs/mcp_transfer/tasks.yaml` on our MCP server, Q4_K_M GGUF on CPU (llama.cpp b13304), temperature 0, direct-answer fallback off. Pass rate with bootstrap 95% CI; Δ in points; exact McNemar against `base`. Rules: [DECISIONS.md](DECISIONS.md) 39. `+sys` = the same model with the system prompt from `configs/data.yaml`, which tells it to answer plain questions itself when no tool fits (DECISIONS.md 42).

| Kind | n | base | tuned_v2 | base+sys | tuned_v2+sys | Δ tuned_v2 | fixed / regressed | McNemar p | Δ base+sys | fixed / regressed | McNemar p | Δ tuned_v2+sys | fixed / regressed | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 25 | 88.0% [72.0, 100.0] | 100.0% [100.0, 100.0] | 88.0% [72.0, 100.0] | 92.0% [80.0, 100.0] | +12.0 | 3 / 0 | 0.250 | +0.0 | 0 / 0 | 1.000 | +4.0 | 1 / 0 | 1.000 |
| parallel | 15 | 93.3% [80.0, 100.0] | 93.3% [80.0, 100.0] | 93.3% [80.0, 100.0] | 100.0% [100.0, 100.0] | +0.0 | 1 / 1 | 1.000 | +0.0 | 0 / 0 | 1.000 | +6.7 | 1 / 0 | 1.000 |
| chained | 10 | 20.0% [0.0, 50.0] | 10.0% [0.0, 30.0] | 0.0% [0.0, 0.0] | 10.0% [0.0, 30.0] | -10.0 | 0 / 1 | 1.000 | -20.0 | 0 / 2 | 0.500 | -10.0 | 0 / 1 | 1.000 |
| notes | 10 | 20.0% [0.0, 50.0] | 20.0% [0.0, 50.0] | 20.0% [0.0, 50.0] | 20.0% [0.0, 50.0] | +0.0 | 0 / 0 | 1.000 | +0.0 | 0 / 0 | 1.000 | +0.0 | 0 / 0 | 1.000 |
| irrelevant | 15 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | +0.0 | 0 / 0 | 1.000 | +0.0 | 0 / 0 | 1.000 | +0.0 | 0 / 0 | 1.000 |
| no_tool | 10 | 100.0% [100.0, 100.0] | 10.0% [0.0, 30.0] | 90.0% [70.0, 100.0] | 10.0% [0.0, 30.0] | -90.0 | 0 / 9 | 0.004 | -10.0 | 0 / 1 | 1.000 | -90.0 | 0 / 9 | 0.004 |
| hinglish | 15 | 73.3% [53.2, 93.3] | 73.3% [53.3, 93.3] | 66.7% [40.0, 93.3] | 66.7% [40.0, 93.3] | +0.0 | 2 / 2 | 1.000 | -6.7 | 0 / 1 | 1.000 | -6.7 | 1 / 2 | 1.000 |
| **overall** | 100 | 76.0% [68.0, 84.0] | 69.0% [60.0, 78.0] | 72.0% [63.0, 81.0] | 67.0% [58.0, 76.0] | -7.0 | 6 / 13 | 0.167 | -4.0 | 0 / 4 | 0.125 | -9.0 | 3 / 12 | 0.035 |

| Behaviour | base | tuned_v2 | base+sys | tuned_v2+sys |
| --- | ---: | ---: | ---: | ---: |
| Tool tasks where it called a tool | 95.8% | 100.0% | 93.1% | 97.2% |
| No-call tasks without a call | 100.0% | 94.1% | 100.0% | 94.1% |
| No-tool tasks answered with the decline | 0.0% | 90.9% | 0.0% | 90.9% |
| Tool calls that returned an error | 4 | 0 | 4 | 2 |
| Calls to a tool that does not exist | 0 | 0 | 0 | 0 |
| Runs that ended without an answer | 0 | 0 | 0 | 0 |
| Mean model turns per task | 1.88 | 1.92 | 1.86 | 1.89 |
| p50 seconds per task (CPU, 4-bit) | 4.62s | 3.58s | 3.48s | 3.44s |

## Limitations

- Single training seed (42); no seed variance is reported for training.
- Follow-up training runs were chosen using dev-subset scores (15% per category, seed 42); every reported number comes from full-category runs.
- API model: `gpt-4o-mini-2024-07-18-FC`, tested on n/a (not run yet). Provider models change behind a fixed name.
- Local cost assumes on-demand market prices for the GPU used, not the free Kaggle/Colab GPU: n/a (no priced local runs yet).
- API cost uses list prices with no cached-input discount, so it is an upper bound.
- BFCL agentic categories (web search, memory, format sensitivity) and the Java/JavaScript/REST/SQL categories are not evaluated.
- Benchmark: `bfcl-eval==2026.3.23`; numbers are not comparable to other BFCL versions.

## Appendix

Per-category accuracy. Each Δ and exact McNemar p-value compares paired per-case pass/fail of that fine-tuned model against `base`.

| Category | Cases | Qwen3-1.7B (base) | Qwen3-1.7B + LoRA (tuned) | Qwen3-1.7B + LoRA v2 (tuned_v2) | Δ tuned−base (pts) | McNemar p (tuned) | Δ tuned_v2−base (pts) | McNemar p (tuned_v2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple_python` | 400 | 92.2% | 90.0% | 93.5% | -2.2 | 0.163 | +1.3 | 0.405 |
| `multiple` | 200 | 93.0% | 92.5% | 93.5% | -0.5 | 1.000 | +0.5 | 1.000 |
| `parallel` | 200 | 82.5% | 89.5% | 88.0% | +7.0 | 0.009 | +5.5 | 0.043 |
| `parallel_multiple` | 200 | 77.5% | 84.5% | 86.5% | +7.0 | 0.029 | +9.0 | 0.003 |
| `irrelevance` | 240 | 85.8% | 58.8% | 82.9% | -27.1 | <0.001 | -2.9 | 0.210 |
| `live_simple` | 258 | 69.0% | 74.8% | 76.0% | +5.8 | 0.014 | +7.0 | 0.010 |
| `live_multiple` | 1053 | 65.7% | 65.6% | 67.6% | -0.1 | 1.000 | +1.9 | 0.150 |
| `live_parallel` | 16 | 62.5% | 50.0% | 68.8% | -12.5 | 0.625 | +6.2 | 1.000 |
| `live_parallel_multiple` | 24 | 62.5% | 58.3% | 58.3% | -4.2 | 1.000 | -4.2 | 1.000 |
| `live_irrelevance` | 884 | 79.5% | 47.9% | 71.7% | -31.7 | <0.001 | -7.8 | <0.001 |
| `live_relevance` | 16 | 81.2% | 100.0% | 81.2% | +18.8 | 0.250 | +0.0 | 1.000 |
| `multi_turn_base` | 200 | 7.5% | 0.5% | 9.0% | -7.0 | <0.001 | +1.5 | 0.581 |
| **Single-turn call** | 2351 | 75.3% | 76.5% | 78.4% | +1.2 | 0.129 | +3.1 | <0.001 |
| **Irrelevance** | 1124 | 80.9% | 50.2% | 74.1% | -30.7 | <0.001 | -6.8 | <0.001 |
| **Relevance** | 16 | 81.2% | 100.0% | 81.2% | +18.8 | 0.250 | +0.0 | 1.000 |
| **Multi-turn task success** | 200 | 7.5% | 0.5% | 9.0% | -7.0 | <0.001 | +1.5 | 0.581 |
