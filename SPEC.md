# ToolCall-LoRA-Eval — Build Spec

Dec 2, 2026 · @Ishan

## Overview

Build an open-source repo, `toolcall-lora-eval`, that fine-tunes a small open model with QLoRA for function calling and benchmarks it against its own base model and one API model on BFCL. It reports tool-call accuracy, task success, steps per task, cost, latency, and a failure taxonomy.

The repo must produce real numbers for this headline claim, whatever they turn out to be:

> A LoRA-tuned 4B model reaches X% of \[API model\]'s BFCL single-turn accuracy at Y% of its cost per 1K calls. On multi-turn it reaches Z%, failing mainly on \[top failure type\].

Pipeline:

1. Evaluate the base model and the API model on BFCL (baselines).
2. Build a decontaminated training set from public function-calling data.
3. Fine-tune the base model with QLoRA.
4. Merge the adapter and serve the tuned model with vLLM.
5. Evaluate the tuned model on the same BFCL categories with the same settings.
6. Compute metrics, classify failures, and generate the report.

Success criteria:

- One command regenerates every results table and plot from saved BFCL outputs.
- A fresh rerun of the tuned model's eval matches the published scores within ±1 point.
- Training data has zero exact or near-duplicate overlap with BFCL test prompts, documented in the README.
- The README shows the results table, cost table, failure breakdown, and limitations.
- Results are reported honestly, including categories where the tuned model loses.

## Scope and non-goals

One base model, one API model, one main LoRA run with at most two iterations, evaluated on BFCL Python single-turn and multi-turn categories.

In scope:

- BFCL non-live and live single-turn Python categories, including irrelevance and relevance detection.
- BFCL `multi_turn_base` (required). The other multi-turn categories are optional, run only if API budget allows.
- Cost and latency measurement for all three models.
- Failure classification for every failed case of the tuned model and the API model.

Non-goals:

- BFCL V4 agentic categories (web search, memory, format sensitivity).
- Java, JavaScript, REST and SQL categories.
- Pretraining, full fine-tuning, DPO or RL.
- Any UI, custom agent framework, or official leaderboard submission.

## Environment and compute

GPU work runs on Linux (Kaggle, Colab, a rented GPU, or WSL2). The Windows machine runs only API evals, analysis and reporting.

| Task | Where it runs | Why |
| --- | --- | --- |
| API-model BFCL eval | Windows, local venv | No GPU needed |
| Base and tuned model BFCL eval | Linux GPU (Kaggle T4 / rented L4 or A10) | vLLM needs Linux + CUDA |
| QLoRA training | Linux GPU (same) | Unsloth needs Linux + CUDA |
| Data prep, decontamination, analysis, report | Windows or Linux | CPU only |

GPU rules:

- T4 and V100 have no bf16. Train and serve in fp16 on them, and use the vLLM backend. BFCL's sglang backend needs SM 80+ GPUs, per the [bfcl-eval docs](https://pypi.org/project/bfcl-eval/).
- If a rented GPU is used, prefer an L4 or A10 (24 GB). Budget cap: USD 20 total.
- Kaggle sessions cap at 12 hours. Training must checkpoint and resume.

Dependencies (pin exact versions in `requirements/*.txt`, record the CUDA and driver versions in `RESULTS_ENV.md`):

- Python 3.10 or 3.11.
- `bfcl-eval==2026.3.23` (latest release as of this spec). Install `bfcl-eval`, not the unrelated `bfcl` package. GPU machines add the `oss_eval_vllm` extra.
- `unsloth`, `trl`, `peft`, `transformers`, `datasets`, `bitsandbytes` for training.
- `vllm` for serving.
- `datasketch` (MinHash) and `rapidfuzz` for decontamination.
- `pandas`, `matplotlib`, `pyyaml`, `typer`, `pytest` for the harness.

Secrets live in `.env` (gitignored): `HF_TOKEN`, the API model's key, `BFCL_PROJECT_ROOT`. Ship `.env.example` with empty values.

## Repository structure

All logic lives in `src/tle/` and is driven by YAML configs. Notebooks only call `src/` code, so every step also runs from the command line.

```
toolcall-lora-eval/
├── README.md
├── SPEC.md                    # this document
├── Makefile
├── pyproject.toml
├── .env.example
├── requirements/
│   ├── base.txt               # harness + analysis (Windows-safe)
│   ├── train.txt              # unsloth, trl, peft, bitsandbytes
│   └── serve.txt              # vllm, bfcl-eval[oss_eval_vllm]
├── configs/
│   ├── models.yaml            # model ids, BFCL handler names, dtypes
│   ├── data.yaml              # sources, mix, sizes, decontam thresholds
│   ├── train.yaml             # QLoRA hyperparameters
│   ├── eval.yaml              # categories, subsets, sampling settings
│   └── pricing.yaml           # API token prices + GPU $/hr, each with an as-of date
├── src/tle/
│   ├── data/                  # download.py, normalize.py, decontaminate.py, build_sft.py
│   ├── train/                 # train_qlora.py, merge_adapter.py
│   ├── eval/                  # run_bfcl.py, latency_bench.py
│   ├── analysis/              # parse_scores.py, metrics.py, failures.py, cost.py
│   └── report/                # tables.py, plots.py, build_readme.py
├── notebooks/                 # kaggle_train.ipynb, kaggle_eval.ipynb
├── data/                      # gitignored, except data/manifest.json
├── runs/<run_id>/             # BFCL result/ + score/, logs, metrics.json (committed)
├── reports/                   # results.md, figures/, failure_samples.md
└── tests/
```

Rules:

- `run_id` = `<YYYYMMDD>_<model_key>_<git sha7>`. Each run folder holds a `run.json` with the config snapshot, package versions, GPU name and wall time.
- Commit BFCL outputs and metrics. Never commit weights, raw datasets or `.env`. Adapters go to the Hugging Face Hub.
- `data/manifest.json` records each dataset's source, revision, row counts before and after filtering, and SHA-256 of the final training file.

Makefile targets:

| Target | Does |
| --- | --- |
| `make data` | Download, normalize and mix training data |
| `make decontam` | Remove BFCL overlaps, write the decontamination report |
| `make train` | QLoRA training from `configs/train.yaml` |
| `make merge` | Merge the adapter into fp16 weights |
| `make eval MODEL=<key>` | BFCL generate + evaluate for one model key |
| `make latency MODEL=<key>` | Latency and throughput benchmark |
| `make analyze` | Metrics, cost and failure classification from `runs/` |
| `make report` | Tables, figures and README results block |
| `make reproduce` | `analyze` + `report` from committed runs, no GPU needed |

## Models under test

Three required models: `Qwen/Qwen3-4B-Instruct-2507` as base, the same model plus our merged LoRA as tuned, and one cheap API model. BFCL already ships handlers for Qwen3-4B-Instruct-2507, the Qwen3 small models, gpt-5-mini and xLAM-2 ([BFCL changelog](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/CHANGELOG.md)).

| Key | Model | Role | Serving |
| --- | --- | --- | --- |
| `base` | Qwen/Qwen3-4B-Instruct-2507 | Baseline and starting weights | vLLM, fp16 |
| `tuned` | `base` + QLoRA adapter, merged to fp16 | What we built | vLLM, fp16, `--local-model-path` |
| `api` | gpt-5-mini-2025-08-07 (default) | Quality and cost ceiling | Provider API |
| `ref` (optional) | Salesforce/xLAM-2-3b-fc-r | Purpose-built tool-calling SLM, for context | vLLM, fp16 |

Rules:

- Before any run, confirm each model's exact BFCL key in the installed package's `SUPPORTED_MODELS.md`. Use the `-FC` (native function calling) variant wherever one exists, and record the key in `configs/models.yaml`.
- `base` and `tuned` use the identical BFCL handler, chat template and sampling settings. Only the weights differ.
- Headroom rule: if `base` single-turn overall accuracy lands within 5 points of `api` in Week 1, switch `base` to `Qwen/Qwen3-1.7B` (FC variant, thinking disabled) and rerun its baseline. Log the switch in the README.
- The API model can be swapped for another cheap FC model in BFCL's list. If it bills reasoning tokens, cost must include them.

`configs/models.yaml` shape:

```yaml
base:
  hf_id: Qwen/Qwen3-4B-Instruct-2507
  bfcl_key: <confirm in SUPPORTED_MODELS.md>
  dtype: float16
  max_model_len: 8192
tuned:
  bfcl_key: <same as base>
  local_model_path: ./artifacts/merged/<run_id>
  hub_adapter_id: <hf-user>/qwen3-4b-toolcall-lora
api:
  bfcl_key: gpt-5-mini-2025-08-07-FC   # confirm
  num_threads: 4
```

## Training data

The training set is about 25K examples built from public function-calling data, with roughly 12% no-call negatives. It is decontaminated against every BFCL test prompt before training.

| Slice | Source | Target size | Purpose |
| --- | --- | --- | --- |
| Single, parallel, multiple calls | [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC-BY-4.0, gated: accept terms on HF) | 20,000 | Core call formatting and argument filling |
| No-call negatives | Built from xLAM rows (below) | 3,000 | Protects irrelevance accuracy |
| Multi-turn | [Salesforce/APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k), if its license allows; else skip | 2,000 | Multi-turn behaviour |
| Internal validation | Held out from the slices above | 1,000 | Early stopping and sanity checks, never BFCL |

The xLAM rows passed format, execution and semantic checks at generation time, per its dataset card. Record each source's revision hash in `data/manifest.json`.

Building the slices:

1. Sample xLAM rows stratified by number of calls in the answer (1, 2, 3+), so parallel calls are not under-represented.
2. Build negatives: take an xLAM query, replace its tool list with 2–4 tools from unrelated rows, and set the target to a short plain-text reply with no tool call ("None of the available tools can do this. …"). Reject any pair where a swapped-in tool name or description shares keywords with the query.
3. Normalize everything to one schema: `{"messages": [...], "tools": [...]}` with OpenAI-style tool definitions and `tool_calls` on assistant messages.
4. Shuffle with seed 42 and write `data/processed/train.jsonl` and `val.jsonl`.

Decontamination (`make decontam`), run against all BFCL test files shipped inside the installed `bfcl_eval` package, every category including ones we don't evaluate:

- Exact match: drop training rows whose normalized user query (lowercased, whitespace-collapsed, punctuation stripped) equals any BFCL question.
- Near duplicate: MinHash on word 5-gram shingles of the user query, 128 permutations. Drop rows with estimated Jaccard ≥ 0.6 against any BFCL question.
- Same task: drop rows where the function name matches a BFCL function and query similarity (`rapidfuzz` token-set ratio) is ≥ 70.
- Write `reports/decontamination.md`: counts removed per rule, 10 random removed examples, and the thresholds used. The README links to it.

Prompt-format parity is mandatory. Training prompts must match what BFCL's handler sends at eval time for the chosen model key. Add `tests/test_format_parity.py`: render one BFCL test case through the handler's prompt builder and one training row through our formatter, then assert the system prompt, tool-block placement and tool-call syntax have the same structure.

## Fine-tuning

One QLoRA run with Unsloth + TRL `SFTTrainer`, loss on assistant tokens only, then at most two follow-up runs that each change one setting.

`configs/train.yaml` defaults:

| Setting | Value |
| --- | --- |
| Quantization | 4-bit NF4, double quant |
| Compute dtype | fp16 on T4/V100, bf16 on Ampere or newer |
| LoRA rank / alpha / dropout | 16 / 32 / 0.0 |
| Target modules | q, k, v, o, gate, up, down projections |
| Max sequence length | p99 of training token lengths, rounded up to a multiple of 1024, capped at 4096; longer rows dropped and counted |
| Optimizer | `adamw_8bit` |
| Learning rate / schedule | 2e-4, cosine, 3% warmup, weight decay 0.01 |
| Batch | 4 per device × 4 grad accumulation = 16 effective |
| Epochs | 1 (2 only if validation loss is still falling at the end of epoch 1) |
| Packing | Off |
| Loss masking | Assistant tokens only (Unsloth `train_on_responses_only`) |
| Gradient checkpointing | Unsloth mode |
| Eval / save | Every 200 steps on `val.jsonl`; keep last 3 checkpoints; resume supported |
| Early stopping | Patience 3 evals on validation loss |
| Seed | 42 |

Procedure:

1. Smoke run: 50 steps on 500 rows. Record seconds per step and peak VRAM in `runs/<run_id>/run.json`.
2. From the measured speed, size the full run to fit the compute budget. If it doesn't fit, reduce the xLAM slice before reducing epochs below 1. Log the decision.
3. Full run. Save the LoRA adapter, then merge it into fp16 weights (`save_pretrained_merged`, `merged_16bit`) with the base tokenizer and chat template.
4. Push the adapter (not the merged weights) to the Hugging Face Hub with a model card: base model, data mix, hyperparameters, decontamination summary, BFCL scores.

Follow-up runs (only after the first eval and failure analysis, max two):

- If irrelevance accuracy dropped vs `base`: raise the negative share to 20%.
- If argument errors dominate: lower the learning rate to 1e-4 or raise rank to 32.
- Change one setting per run, and keep every run's scores in the results table.

## Serving and inference

Local models are served by vLLM through BFCL's own launcher for accuracy runs, and by a standalone vLLM server for latency runs. The API model is called through BFCL's handler.

- Accuracy runs: `bfcl generate --backend vllm`, fp16, `--gpu-memory-utilization 0.9`, max model length 8192. BFCL starts and stops the server.
- Tuned model: pass the merged weights with `--local-model-path` under the base model's BFCL key. BFCL can also load adapters directly (`--enable-lora --lora-modules name="path"`, vLLM only, per the [bfcl-eval docs](https://pypi.org/project/bfcl-eval/)). Use merged weights as the primary path and keep the adapter path as a fallback.
- Latency runs: start `vllm serve` yourself with the same dtype and max length, then run `latency_bench.py` against its OpenAI-compatible endpoint.
- Sampling: keep BFCL's default generation settings for every model. Never override them per model. Record the effective temperature and max tokens in `run.json`.
- Variance: run `multi_turn_base` twice for `tuned` and `api` and report both runs. Single-turn categories run once.
- API calls: `--num-threads` set to stay under the provider's rate limit. Log retries and failed calls; a failed call counts as a wrong answer, not a skipped one.

## Evaluation protocol

Every model runs the same 12 BFCL categories, 3,691 cases in total, with identical settings. Case counts below are from the [EvalScope BFCL-v4 page](https://evalscope.readthedocs.io/en/latest/benchmarks/bfcl_v4.html), which pins the same `bfcl-eval==2026.3.23`; `run_bfcl.py` must assert them against the installed package.

| Group | Category | Cases | Required |
| --- | --- | --- | --- |
| Non-live | `simple_python` | 400 | Yes |
| Non-live | `multiple` | 200 | Yes |
| Non-live | `parallel` | 200 | Yes |
| Non-live | `parallel_multiple` | 200 | Yes |
| Non-live | `irrelevance` | 240 | Yes |
| Live | `live_simple` | 258 | Yes |
| Live | `live_multiple` | 1,053 | Yes |
| Live | `live_parallel` | 16 | Yes |
| Live | `live_parallel_multiple` | 24 | Yes |
| Live | `live_irrelevance` | 884 | Yes |
| Live | `live_relevance` | 16 | Yes |
| Multi-turn | `multi_turn_base` | 200 | Yes |
| Multi-turn | `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context` | 200 each | Optional |

Commands (`run_bfcl.py` builds these from `configs/eval.yaml`; `$CATS` is the comma-separated required list):

```bash
# API model (Windows is fine)
bfcl generate --model $API_KEY --test-category $CATS --num-threads 4 \
  --result-dir runs/$RUN/result
bfcl evaluate --model $API_KEY --test-category $CATS \
  --result-dir runs/$RUN/result --score-dir runs/$RUN/score

# Base model (Linux GPU)
bfcl generate --model $BASE_KEY --test-category $CATS --backend vllm \
  --num-gpus 1 --gpu-memory-utilization 0.9 --result-dir runs/$RUN/result

# Tuned model: same BFCL key, merged weights, its own result dir
bfcl generate --model $BASE_KEY --test-category $CATS --backend vllm \
  --num-gpus 1 --gpu-memory-utilization 0.9 \
  --local-model-path artifacts/merged/$TRAIN_RUN --result-dir runs/$RUN/result
```

Rules:

- `base` and `tuned` share one BFCL key, so each run must write to its own `runs/<run_id>/` via `--result-dir` and `--score-dir`. Never let two runs share BFCL's default `result/` folder.
- Dev subset: 15% of each category, at least 10 cases each, seed 42, written to `test_case_ids_to_generate.json`. Run it with `--run-ids` and score it with `--partial-eval`. Use it only for smoke tests and follow-up-run decisions.
- Reported numbers always come from full-category runs. The README states that follow-up runs were chosen using dev-subset scores.
- Run order: API dev subset (pipeline smoke test) → `base` full → `api` full → `tuned` full.
- Keep BFCL's inference logs for every run; add `--include-input-log` on dev runs only, to keep file sizes down.

## Metrics

Accuracy comes from BFCL's own per-category scores; we aggregate them ourselves. Never use BFCL's `Overall Acc` column: it counts unevaluated categories (agentic, Java, JS) as 0, per the [bfcl-eval docs](https://pypi.org/project/bfcl-eval/).

| Metric | Definition | Source |
| --- | --- | --- |
| Per-category accuracy | BFCL score for each category | `score/*_score.json` |
| Single-turn call accuracy | Case-weighted accuracy over the 8 call categories (4 non-live + 4 live, excluding irrelevance and relevance) | Computed |
| Irrelevance detection | Case-weighted accuracy over `irrelevance` + `live_irrelevance` | Computed |
| Relevance detection | `live_relevance` accuracy | BFCL |
| Function selection accuracy | Share of call-category cases with the correct function name(s), regardless of arguments | From BFCL error types |
| Argument accuracy | Of cases with correct function(s), share with all arguments correct | From BFCL error types |
| Task success | `multi_turn_base` accuracy: a case passes only if every turn passes BFCL's state and response checks | BFCL |
| Steps per task | Mean model calls per multi-turn case, reported separately for passed and failed cases, plus the ratio to ground-truth call count | Inference logs |
| Cost per 1K cases | API: tokens × list price (reasoning tokens included). Local: GPU $/hr × eval wall-clock hours ÷ cases × 1,000 | `pricing.yaml` + logs |
| Training cost | GPU hours × $/hr for the final run, reported once | `run.json` |
| Latency | p50 and p95 end-to-end seconds per request, concurrency 1, on 200 fixed single-turn cases (stratified, seed 42) | `latency_bench.py` |
| Throughput | Requests per second at concurrency 16, local models only | `latency_bench.py` |

Cost rules:

- Token counts come from BFCL result entries if they record them; otherwise from provider usage fields logged by our wrapper. Never estimate tokens from character counts.
- Kaggle and Colab GPUs are free, so local cost uses the market hourly price of the same GPU type, set in `pricing.yaml` with its source and date.
- Wall-clock time excludes model download, includes server startup.
- Report the break-even point: how many cases until `tuned` (training + serving) costs less than `api`.

Statistics:

- 95% confidence intervals for every aggregate accuracy: bootstrap over cases, 1,000 resamples, seed 42.
- `tuned` vs `base` on each aggregate: McNemar's test on paired per-case pass/fail. Report the p-value next to the delta.
- Headline ratios: quality = `tuned` single-turn call accuracy ÷ `api`'s; cost = `tuned` cost per 1K ÷ `api`'s.

## Failure taxonomy

Every failed case of every model gets exactly one label, assigned by rules first. The mapping from BFCL error types to labels lives in `configs/failure_map.yaml`.

Build the map from real data: first dump every distinct `error_type` string from the `base` and `api` score files, then map each one. Never guess BFCL's strings.

| Label | Applies to | Definition |
| --- | --- | --- |
| `parse_error` | Single-turn | Output could not be decoded into function calls |
| `no_call` | Single-turn | Plain-text answer when a call was required |
| `spurious_call` | Single-turn | Called a function on an irrelevance case |
| `wrong_function` | Both | Selected the wrong function |
| `hallucinated_function` | Both | Called a function not in the provided tool list |
| `wrong_call_count` | Single-turn | Missed or extra calls in parallel/multiple cases |
| `missing_required_arg` | Both | A required argument is absent |
| `hallucinated_arg` | Both | An argument not in the schema |
| `wrong_arg_type` | Both | Argument has the wrong type |
| `wrong_arg_value` | Both | Right argument, wrong value |
| `loop` | Multi-turn | Same function with same arguments called 3+ times in one turn |
| `premature_stop` | Multi-turn | Fewer calls than ground truth and final state mismatched |
| `state_mismatch` | Multi-turn | Final environment state wrong, not explained by a label above |
| `other` | Both | Unmapped. Must stay under 5% of failures; otherwise extend the map |

Process:

1. Single-turn labels come straight from the mapped BFCL error types.
2. Multi-turn labels come from rules over the inference logs, in the table's order (first match wins).
3. Optional: an LLM may label multi-turn cases the rules leave as `state_mismatch`. Record its model, prompt and outputs in `runs/`.
4. Hand-check 50 random labels across models and report agreement in the README.

Outputs:

- Counts per label per model, plus a stacked bar figure.
- A `fixed vs regressed` table for `tuned` against `base`, per category: cases `base` failed and `tuned` passed, and the reverse. Read regressions first.
- `reports/failure_samples.md`: 3 examples for each of the top 5 labels, showing the query, tools, expected call and model output.

## Deliverables

The public repo, the adapter on the Hugging Face Hub, and a short write-up. `make report` generates every table and figure; nothing is typed by hand.

README, in this order:

1. Headline: the claim from the Overview with real numbers, in 2–3 sentences.
2. Main results table: one row per model; columns for single-turn call accuracy (with CI), irrelevance, relevance, multi-turn task success, cost per 1K cases, p50 / p95 latency.
3. Figures (below).
4. Reproduce: `make reproduce` (no GPU, from committed runs) and the full rerun steps.
5. Data and decontamination summary, linking `reports/decontamination.md`.
6. Training details, linking the Hub model card.
7. Limitations, stated plainly: single training seed, dev subset used for follow-up decisions, API model version and test date, GPU price assumption, no BFCL agentic categories.
8. Appendix: full per-category table with McNemar p-values.

Figures (matplotlib, PNG at 1600 px wide plus SVG, one fixed colour per model across all figures):

- Accuracy vs cost: single-turn call accuracy on the y-axis, cost per 1K cases on a log x-axis, one labelled point per model.
- Per-category accuracy: grouped bars, one group per category, one bar per model.
- Failure breakdown: stacked bars of failure labels per model.
- Fixed vs regressed: diverging bars per category for `tuned` against `base`.

Other outputs:

- `reports/writeup.md`: 1,200–1,500 words covering problem, setup, results, what broke and why, and what to try next. Ready to post on a blog or LinkedIn.
- Hub model card for the adapter: base model, data mix, hyperparameters, decontamination summary, BFCL table, limitations.
- `reports/resume_bullets.md`: two resume bullets filled from the final numbers, each under 30 words.

## Milestones

Three weeks, each ending in a gate that must pass before the next week starts.

**Week 1: harness, data and baselines**

- [ ] Scaffold the repo, configs, Makefile, `.env.example`, and CI running `pytest` + `ruff`.
- [ ] `run_bfcl.py` wraps generate and evaluate, writes `run.json`, and asserts category counts.
- [ ] Generate the dev subset file.
- [ ] API dev-subset smoke run, end to end through `parse_scores.py`.
- [ ] `base` full run on GPU and `api` full run.
- [ ] Build `failure_map.yaml` from real error types; label `base` and `api` failures.
- [ ] Apply the headroom rule and log the outcome.
- [ ] Data pipeline and decontamination, with `reports/decontamination.md`.
- [ ] `test_format_parity.py` passes.

Gate: `make analyze && make report` produces a results table with `base` and `api` rows, and the parity test is green.

**Week 2: training and tuned eval**

- [ ] 50-step smoke training run; record seconds per step and peak VRAM.
- [ ] Full QLoRA run, merge, push the adapter to the Hub.
- [ ] `tuned` full eval and latency benchmarks for all models.
- [ ] Failure labels and the fixed vs regressed table for `tuned`.
- [ ] Up to two follow-up runs, each screened on the dev subset, then run in full only if kept.

Gate: the `tuned` row has CIs and McNemar p-values, and the Hub adapter reproduces its dev-subset score within ±1 point in a fresh session.

**Week 3: report and polish**

- [ ] Figures, README, write-up, model card and resume bullets.
- [ ] Fresh-clone check: on a clean machine, install `requirements/base.txt` and confirm `make reproduce` regenerates identical tables.
- [ ] Optional, budget permitting: the three extra multi-turn categories and the `ref` model.

Gate: every success criterion in the Overview is met.

## Risks and fallbacks

The biggest risk is fine-tuning making the model worse at knowing when not to call a tool. Each risk below has a signal to watch and a pre-decided response.

| Risk | Signal | Response |
| --- | --- | --- |
| Tuning causes over-calling or forgets general skills | `tuned` drops more than 3 points vs `base` on irrelevance or any category, on the dev subset | Raise negatives to 20%, lower LR to 1e-4, keep 1 epoch. If it still regresses, report it as a finding |
| Base model already near the ceiling | `base` within 5 points of `api` on single-turn call accuracy | Headroom rule: switch to Qwen3-1.7B |
| Train/eval prompt-format mismatch | `parse_error` share jumps for `tuned` | Fix the formatter until `test_format_parity.py` passes, then retrain |
| Training too slow for free GPUs | Smoke run projects past one 12-hour Kaggle session per epoch | Checkpoint and resume, cut the xLAM slice to 12K, or rent an L4 within the USD 20 cap |
| API cost overrun | Projected full-run cost from the dev-subset run exceeds USD 15 | Switch to a cheaper FC model from BFCL's list |
| BFCL handler breaks for the chosen key | Errors or empty outputs in the smoke run | Serve with `vllm serve` and use `--skip-server-setup`, or pick the non-FC key and record why |
| Dataset access or license blocks | Gated access denied, or APIGen-MT license disallows use | Drop the multi-turn slice, or substitute another permissively licensed function-calling set and record its license |
| Multi-turn scores near zero for a 4B model | `multi_turn_base` under 10% for `base` and `tuned` | Keep it in the report; the failure analysis becomes the multi-turn story |

Project the API cost before any full run: dev-subset token totals ÷ 0.15 × list price.

## Working rules for Claude Code

Build milestone by milestone, verify every external name against installed packages, and stop at each gate to report.

- Read this whole spec first. Keep it in the repo root as `SPEC.md`. Log every deviation, with date and reason, in `DECISIONS.md`.
- Verify, never assume. Before using a BFCL model key, category name, CLI flag, output path or error-type string, check it against the installed `bfcl-eval` (`bfcl --help`, `SUPPORTED_MODELS.md`, `TEST_CATEGORIES.md`). Do the same for Unsloth, TRL and vLLM APIs.
- The developer works on Windows with PowerShell and VS Code. Expose every step as `python -m tle <command>` (Typer CLI); the Makefile is only a thin wrapper. Use `pathlib` everywhere.
- GPU steps run on Kaggle or a rented Linux GPU. Provide a notebook or script that calls `src/` code, plus the exact commands to run there. Don't assume a local GPU.
- Ask before spending money. Any full API run or rented GPU needs the developer's confirmation, with the projected cost shown.
- Never type, round or hand-edit a reported number. Everything in the README comes from `runs/` through `make report`.
- Never commit secrets, weights or raw datasets.
- Tests with small fixtures for: decontamination rules, format parity, failure mapping, metric aggregation, bootstrap CIs, McNemar, cost math.
- Python 3.10+, type hints, `ruff`, standard `logging`, small modules. No logic inside notebooks.
- At each gate, report: what was built, the numbers produced, anything that deviated from this spec, and what's next.
