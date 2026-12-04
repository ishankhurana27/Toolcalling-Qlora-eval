# Results

_Headline pending: needs full `tuned` and `api` runs with costs. Models with results so far: base._

### Main results

| Model | Single-turn call acc. [95% CI] | Irrelevance | Relevance | Multi-turn task success | Cost / 1K cases | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 75.3% [73.3, 77.1] | 80.9% [78.6, 83.1] | 81.2% [62.5, 100.0] | 7.5% [4.0, 11.5] | n/a | 1.03s / 3.09s |

Accuracy is case-weighted over BFCL categories (we never use BFCL's `Overall Acc`, which counts unevaluated categories as 0). Brackets are 95% bootstrap CIs over cases (1,000 resamples, seed 42).

| Model | Function selection | Argument acc. | Steps/task (passed) | Steps/task (failed) | Steps / GT calls | Throughput (req/s @16) | Inference errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B (base) | 92.0% | 81.9% | 7.87 | 8.03 | 1.48 | 3.64 | 1 |

### Figures

![Accuracy vs cost](figures/accuracy_vs_cost.png)

![Per-category accuracy](figures/per_category.png)

![Failure breakdown](figures/failure_breakdown.png)

![Fixed vs regressed](figures/fixed_vs_regressed.png)

### Cost

| Model | Cases | Basis | Total | Per 1K cases |
| --- | ---: | --- | ---: | ---: |
| Qwen3-1.7B (base) | n/a | n/a | n/a | n/a |

### Failure breakdown

| Label | Qwen3-1.7B (base) |
| --- | ---: |
| `no_call` | 82 (8%) |
| `spurious_call` | 215 (22%) |
| `wrong_function` | 115 (12%) |
| `hallucinated_function` | 3 (0%) |
| `wrong_call_count` | 60 (6%) |
| `missing_required_arg` | 52 (5%) |
| `hallucinated_arg` | 8 (1%) |
| `wrong_arg_type` | 5 (1%) |
| `wrong_arg_value` | 427 (43%) |
| `premature_stop` | 14 (1%) |
| `state_mismatch` | 2 (0%) |
| `other` | 1 (0%) |
| **total failed** | 984 |

Examples for the top labels: [failure_samples.md](failure_samples.md).

### tuned vs base: fixed and regressed cases

_Needs paired `base` and `tuned` runs._

### Multi-turn variance

_No repeat runs yet._

**Analysis warnings**

- base: cost not computed: No $/hr for GPU 'Tesla T4' in configs/pricing.yaml (set usd_per_hr, as_of, source)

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

| Category | Cases | Qwen3-1.7B (base) | Δ tuned−base (pts) | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| `simple_python` | 400 | 92.2% | n/a | n/a |
| `multiple` | 200 | 93.0% | n/a | n/a |
| `parallel` | 200 | 82.5% | n/a | n/a |
| `parallel_multiple` | 200 | 77.5% | n/a | n/a |
| `irrelevance` | 240 | 85.8% | n/a | n/a |
| `live_simple` | 258 | 69.0% | n/a | n/a |
| `live_multiple` | 1053 | 65.7% | n/a | n/a |
| `live_parallel` | 16 | 62.5% | n/a | n/a |
| `live_parallel_multiple` | 24 | 62.5% | n/a | n/a |
| `live_irrelevance` | 884 | 79.5% | n/a | n/a |
| `live_relevance` | 16 | 81.2% | n/a | n/a |
| `multi_turn_base` | 200 | 7.5% | n/a | n/a |
| **Single-turn call** | 2351 | 75.3% | n/a | n/a |
| **Irrelevance** | 1124 | 80.9% | n/a | n/a |
| **Relevance** | 16 | 81.2% | n/a | n/a |
| **Multi-turn task success** | 200 | 7.5% | n/a | n/a |
