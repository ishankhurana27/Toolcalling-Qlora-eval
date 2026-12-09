# Results

_Headline pending: needs full `tuned` and `api` runs with costs. Models with results so far: base, tuned._

### Main results

| Model | Single-turn call acc. [95% CI] | Irrelevance | Relevance | Multi-turn task success | Cost / 1K cases | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 75.3% [73.3, 77.1] | 80.9% [78.6, 83.1] | 81.2% [62.5, 100.0] | 7.5% [4.0, 11.5] | n/a | 1.03s / 3.09s |
| Qwen3-1.7B + LoRA (tuned) | 76.5% [74.8, 78.3] | 50.2% [47.4, 53.1] | 100.0% [100.0, 100.0] | 0.5% [0.0, 1.5] | n/a | 1.34s / 3.58s |

Accuracy is case-weighted over BFCL categories (we never use BFCL's `Overall Acc`, which counts unevaluated categories as 0). Brackets are 95% bootstrap CIs over cases (1,000 resamples, seed 42).

| Model | Function selection | Argument acc. | Steps/task (passed) | Steps/task (failed) | Steps / GT calls | Throughput (req/s @16) | Inference errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 92.0% | 81.9% | 7.87 | 8.03 | 1.48 | 3.64 | 1 |
| Qwen3-1.7B + LoRA (tuned) | 96.0% | 79.7% | 10.00 | 21.00 | 4.20 | 3.22 | 2 |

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

### Failure breakdown

| Label | Qwen3-1.7B (base) | Qwen3-1.7B + LoRA (tuned) |
| --- | ---: | ---: |
| `no_call` | 82 (8%) | 12 (1%) |
| `spurious_call` | 215 (22%) | 560 (43%) |
| `wrong_function` | 115 (12%) | 44 (3%) |
| `hallucinated_function` | 3 (0%) | 1 (0%) |
| `wrong_call_count` | 60 (6%) | 41 (3%) |
| `missing_required_arg` | 52 (5%) | 49 (4%) |
| `hallucinated_arg` | 8 (1%) | 5 (0%) |
| `wrong_arg_type` | 5 (1%) | 7 (1%) |
| `wrong_arg_value` | 427 (43%) | 398 (30%) |
| `loop` | 0 (0%) | 190 (14%) |
| `premature_stop` | 14 (1%) | 1 (0%) |
| `state_mismatch` | 2 (0%) | 1 (0%) |
| `other` | 1 (0%) | 2 (0%) |
| **total failed** | 984 | 1311 |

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

### Multi-turn variance

| Model | multi_turn_base: run 1 / run 2 … |
| --- | --- |
| Qwen3-1.7B + LoRA (tuned) | 0.5% / 0.5% |

**Analysis warnings**

- base: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)
- tuned: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)
- training cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)

## Limitations

- Single training seed (42); no seed variance is reported for training.
- Follow-up training runs were chosen using dev-subset scores (15% per category, seed 42); every reported number comes from full-category runs.
- API model: `gpt-5-mini-2025-08-07-FC`, tested on n/a (not run yet). Provider models change behind a fixed name.
- Local cost assumes on-demand market prices for the GPU used, not the free Kaggle/Colab GPU: n/a (no priced local runs yet).
- API cost uses list prices with no cached-input discount, so it is an upper bound.
- BFCL agentic categories (web search, memory, format sensitivity) and the Java/JavaScript/REST/SQL categories are not evaluated.
- Benchmark: `bfcl-eval==2026.3.23`; numbers are not comparable to other BFCL versions.

## Appendix

Per-category accuracy. Δ and the exact McNemar p-value compare paired per-case pass/fail of `tuned` against `base`.

| Category | Cases | Qwen3-1.7B (base) | Qwen3-1.7B + LoRA (tuned) | Δ tuned−base (pts) | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `simple_python` | 400 | 92.2% | 90.0% | -2.2 | 0.163 |
| `multiple` | 200 | 93.0% | 92.5% | -0.5 | 1.000 |
| `parallel` | 200 | 82.5% | 89.5% | +7.0 | 0.009 |
| `parallel_multiple` | 200 | 77.5% | 84.5% | +7.0 | 0.029 |
| `irrelevance` | 240 | 85.8% | 58.8% | -27.1 | <0.001 |
| `live_simple` | 258 | 69.0% | 74.8% | +5.8 | 0.014 |
| `live_multiple` | 1053 | 65.7% | 65.6% | -0.1 | 1.000 |
| `live_parallel` | 16 | 62.5% | 50.0% | -12.5 | 0.625 |
| `live_parallel_multiple` | 24 | 62.5% | 58.3% | -4.2 | 1.000 |
| `live_irrelevance` | 884 | 79.5% | 47.9% | -31.7 | <0.001 |
| `live_relevance` | 16 | 81.2% | 100.0% | +18.8 | 0.250 |
| `multi_turn_base` | 200 | 7.5% | 0.5% | -7.0 | <0.001 |
| **Single-turn call** | 2351 | 75.3% | 76.5% | +1.2 | 0.129 |
| **Irrelevance** | 1124 | 80.9% | 50.2% | -30.7 | <0.001 |
| **Relevance** | 16 | 81.2% | 100.0% | +18.8 | 0.250 |
| **Multi-turn task success** | 200 | 7.5% | 0.5% | -7.0 | <0.001 |
