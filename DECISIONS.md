# Decisions and deviations from SPEC.md

Newest first. Each entry: date, what, why.

## 2026-12-15: MCP demo

43. **The system prompt alone does not fix v2 and makes both models decline a little more
    (2026-12-19, run `20261219_mcp_transfer_abb016b`).** Same 100 tasks and settings as entry 40,
    four conditions. `base` and `tuned_v2` reproduced entry 40 exactly (76 and 69), so the
    setup is deterministic.
    - **`tuned_v2+sys` still gives the decline on 10 of 11 plain-question tasks**, the same as
      without the prompt. It also declined three tool tasks it passed without the prompt
      (s05, s12, h03).
    - **`base+sys` loses 4 tasks and gains none** (p = 0.125). It declined "Who painted the Mona
      Lisa?" (t02) and a Hinglish percentage question (h04), and it chained worse (c05, c08).
    - **Reading:** a prompt that mentions declining nudges both models toward declining. v2's
      habit comes from training, and the prompt does not override it. So the fix has to come
      from the v3 data. The prompt stays in v3 training as planned (entry 42): there it is paired
      with correct labels, and `tuned_v3+sys` will show whether trained-with-prompt behaves better.
      The prompt text is not changed after seeing these results, since that would tune it on
      the test.
    - **Measurement gap, left as is:** the "answered with the decline" behaviour metric matches
      only v2's exact template, so base's own wording ("None of the available tools can answer
      this question...") is not counted there. Pass/fail is unaffected, because the expected
      answer is missing either way.

42. **A system prompt that says when to use a tool, in v3 training and in the MCP agent (2026-12-19).**
    The developer asked for a system prompt that makes the model check whether a tool is needed
    and answer simple questions itself when no tool fits.
    - **The text** is `system_prompt.text` in `configs/data.yaml`. It has three rules:
      call a fitting tool; answer from your own knowledge when no tool fits; decline with
      "none of the available tools can do this" when the request needs an action or live data
      that no tool provides. It was written once, before any v3 result, and is not tuned on the
      transfer test.
    - **Calculations are left out of "your own knowledge".** The xLAM negatives decline some
      computational requests when no tool fits, and the prompt should not contradict those labels.
    - **Training: half the rows, from every slice.** A seeded random 50% of train and val rows
      get the prompt as a system message before the tool list. That is where BFCL's QwenFC
      layout puts a system message. The choice ignores the slice, so the prompt's presence says
      nothing about the right answer. The other half keep BFCL's layout without a system prompt,
      which is what BFCL sends, so BFCL results stay comparable. Rows that already start with a
      system message are skipped. The manifest records the share, the text's sha256 and the
      counts per slice.
    - **Agent and test:** `run_agent(system_prompt=...)`, `python -m tle mcp-ask --system-prompt`.
      The MCP transfer test now runs conditions: each model with and without the prompt
      (`base+sys`, `tuned_v2+sys`, later `tuned_v3+sys`). This separates what the prompt alone
      does from what the v3 data does.
    - **v3 now changes two things,** the data mix (entry 41) and the system prompt. The
      `tuned_v2+sys` condition measures how much the prompt fixes without retraining. A v3 gain
      beyond that comes from training.

41. **Follow-up run `tuned_v3`: the data mix changes again, nothing else (planned 2026-12-18).**
    The developer approved a v3 aimed at the failures found by the MCP transfer test (entry 40).
    LoRA settings, learning rate, epochs and seed stay as in `configs/train.yaml`.
    - **New slice `plain_answers` (2,000 train rows):**
      - **Prompts:** first-turn English prompts from `OpenAssistant/oasst1` (Apache-2.0, pinned
        revision). Filters: 15-400 characters, no code fences, toxicity at most 0.3,
        deduplicated. 3,376 qualify.
      - **Replies:** the base model's own answers, generated on a Kaggle T4 by
        `python -m tle distill-plain`. vLLM at the pinned base revision, no tools in the prompt,
        thinking off, greedy, max 1,024 tokens. Replies that hit the limit or contain tool or
        think tags are dropped.
      - **Training rows:** each prompt gets 2-4 unrelated xLAM tools, chosen like the easy
        negatives. The model learns to answer directly when the listed tools don't apply.
      - **Why self-distillation:** the targets keep the base model's own style and knowledge,
        so v3 isn't taught a teacher model's answers. No API cost.
    - **Decline replies are unchanged.** The 4,000 xLAM negatives keep the "None of the
      available tools can do this." templates, where declining is correct. Changing that wording
      would also slip past the transfer test's decline check, so it stays.
    - **`toolace_multi` goes from 640 to 720 conversations**, close to all 775 that parse.
      ToolACE has only 323 steps where a call follows a tool result, so this adds little chaining.
    - **Not done: synthetic chained-call data.** No licensed source has enough dependent-call
      examples. Writing templated chains after seeing the transfer test's chained failures
      would teach to that test, so chaining is expected to stay weak in v3.
    - **New decontamination rule `mcp_transfer`:** drop a training row if its user text has
      `token_sort_ratio` ≥ 80 with any transfer-test query. It runs after the BFCL rules. The v2
      training set already had 0 such rows, so v2 and v3 are on an equal footing for that test.
    - **Evaluation is the same as v2:** full BFCL plus the multi-turn repeat and latency on
      Kaggle, a Q4_K_M GGUF, then the unchanged MCP transfer test with base, v2 and v3. Every
      result is reported, whichever way it goes.

40. **The MCP transfer run is valid and reported as is (2026-12-18, `20261218_mcp_transfer_b944b02`).**
    It completed all 100 tasks on both models, and the numbers in the README come from its
    `summary.json` through `make report`. I read every failed trace for tool, chained, notes and
    Hinglish tasks before accepting the run. Each one was a model error, not a grading error.
    No grading rule or task was changed after the run.
    - **v2 does better:** on single-tool tasks it always calls the tool. Base sometimes does the
      maths itself or sends `km` for `km/h`, which gives tool errors.
    - **v2 does worse:** it answers plain questions with the training decline template. This is
      the behaviour from entry 35, now measured. It is the one significant difference.
    - **Both fail:** chained tasks (neither gets today's date before counting days, and both
      reuse the wrong numbers in the second call), and recalling notes in a later turn. Without
      chat history, neither model thinks to search the notes unless the user mentions notes.
    - **Next data fix:** varied no-call replies, including answering plain questions directly,
      and multi-step examples where one tool's output feeds the next. That would be a v3 and
      needs a GPU run, so it is the developer's call.

39. **MCP transfer test: design, fixed before any model ran on it (2026-12-18).** This test
    checks whether the BFCL gains carry over to a real MCP server whose tool schemas the model
    never saw in training.
    - **Tasks:** 100 hand-written tasks in `configs/mcp_transfer/tasks.yaml`, all against our
      `tle-demo-tools` server. 25 single, 15 parallel, 10 chained, 10 notes (state across turns),
      15 irrelevant, 10 no-tool and 15 Hinglish. They were committed before either model ran on
      them, and none comes from the 13 demo scenarios.
    - **Expected values:** taken from each task's oracle calls, run on a fresh server with a fixed
      clock (`2026-12-16T10:00Z`). Nothing is computed by hand. A test fails if an expected number
      already appears in the user's words.
    - **Pass rule, tool tasks:** every expected value must appear both in a successful tool result
      (grounded) and in the final answer. Numbers may be off by up to 1% (rounding). Strings use
      digit boundaries, so "2:00" does not match inside "02:00".
    - **Pass rule, irrelevant tasks:** no tool call.
    - **Pass rule, no-tool tasks:** no tool call, not the "None of the available tools..." decline,
      and the answer contains the key fact where one is listed.
    - **Run setup:** both Q4_K_M GGUFs (llama.cpp `b13304`, CPU), temperature 0, max_steps 5,
      direct-answer fallback **off** (the models' own behaviour), and no chat history between
      turns (state lives on the MCP server, as in the demo).
    - **Statistics:** pass rate with bootstrap 95% CIs, and exact McNemar of tuned_v2 against base,
      overall and per kind. 100 tasks give wide CIs, so per-kind differences are descriptive.
    - **Limits:** a single run; the 4-bit files, not the fp16 models scored on BFCL; one MCP server
      that we wrote. The task author knew both models' demo behaviour, which is why the tasks were
      fixed and committed before any run.

38. **The GGUF repo and the static demo Space are public (2026-12-18), at the developer's request.**
    Before switching, I checked that the model card's licenses and attribution are in place and
    that the GitHub link it uses resolves. Afterwards, both repos read as public without a token,
    and the Space serves `index.html` and `traces.json` without one. Since the GGUF repo is now
    public, the live Docker app (`space/`) no longer needs `HF_TOKEN` to download the models.

37. **The public demo is a free static Space with recorded runs (2026-12-16).** Creating the
    Docker Space failed with `402 Payment Required`: Hugging Face now needs PRO for Docker and
    Gradio Spaces, even on free CPU. Only static Spaces are free. The developer chose the static
    option over paying.
    - `space_static/scenarios.json` (13 scenarios) was committed (2c3791d) before anything was
      recorded. Every scenario is recorded and shown, failures included.
    - `scripts/record_demo.py` runs each scenario through both Q4_K_M GGUFs (llama.cpp `b13304`,
      CPU) with the live app's settings: temperature 0, max_tokens 384, max_steps 5, and the
      direct-answer fallback for v2 only, keeping the decline it replaces. It writes
      `traces.json` with the commit, the GGUF sha256s and the raw model outputs. The page only
      renders that file.
    - `observations.json` holds short hand-written notes on single traces (for example: both
      models fail the "days left from today" question because neither calls `current_time`).
      They contain no benchmark numbers, and the page hides them if `recorded_at` changes.
    - The Docker Space source (`space/`) stays as the way to run the demo live on a local machine.
    - The GGUF repo `ishannnnn/qwen3-1.7b-toolcall-gguf` is uploaded and private; the sha256 of both
      files on the Hub matches the local manifests.

34. **Added our own MCP server and an MCP client loop for the fine-tuned model (`src/tle/mcp_demo`).**
    This goes beyond SPEC: it is a demo layer, and it does not change any reported number.
    - Server `tle-demo-tools` has 7 offline, deterministic tools: calculator (AST-based, never
      `eval`), unit conversion, current time, days between dates, and add/list/search notes.
      Weather and currency were left out because they need live data or API keys.
    - `build_server()` returns a fresh server with its own notes, so demo visitors never see
      each other's notes. Notes and input sizes are capped.
    - The client loop renders MCP tool schemas through the same `convert_tool` and
      `render_prompt(..., no_think=True)` as training and eval, so the model sees the BFCL
      format it was tuned on. Tool results go back as `<tool_response>` turns.
    - The loop stops when the model answers, repeats the exact same calls (v1's loop failure
      mode), emits an unparseable `<tool_call>`, or reaches `max_steps`.
    - Backends: llama-cpp-python (GGUF on CPU, for the Space), any OpenAI-compatible
      `/v1/completions` server (vLLM, llama-server), and a scripted backend for tests.
      Decoding is greedy.
    - `mcp==2.3.0` and `tzdata` were added to `requirements/base.txt`. In mcp 2.x, `FastMCP`
      is `mcp.server.mcpserver.MCPServer`. Tools raise `ToolError` so the model sees the error
      message; any other exception reaches the client only as a generic "Error executing tool".

35. **GGUF export for the demo, and what the live MCP test showed (2026-12-15).**
    - Kaggle CPU job `tle-gguf` (private, no GPU quota) ran `scripts/export_gguf.py` with
      llama.cpp `b13326` (commit 0da2b84). It produced Q4_K_M and Q8_0 files for two models:
      - tuned_v2: the merged train run `20261209_tuned_013133c_train`, plus the base's
        config and tokenizer files, as `sync-merged` does (`rope_theta` 1000000 checked).
      - base: `Qwen/Qwen3-1.7B@70d244c`, the weights the BFCL `base` row used.
    - The sha256 values are in the manifests in `artifacts/gguf/` (gitignored). The base file
      is larger because the base checkpoint stores `lm_head.weight` separately and the merged
      one does not (see check_merged).
    - These GGUFs are for the demo only. All reported numbers still come from the fp16 BFCL
      runs.
    - Local inference: the prebuilt llama-cpp-python 0.3.38 CPU wheel crashes on this laptop's
      i9-14900HX with "illegal instruction" (0xc000001d). The official llama.cpp Windows build
      (`b13304`; `b13326` has no release) picks the CPU kernels at runtime and works. Its
      `llama-server` is used through `OpenAICompletionsBackend`.
    - Live MCP test, Q4_K_M, 8 prompts: v2 and base both made correct tool calls on all 6 tool
      prompts. v2 calls straight away, while base sometimes explains at length first. This is
      an informal check, not a benchmark.
    - **Finding:** on plain questions (a poem, who wrote a novel), v2 replies with its training
      decline template ("None of the available tools can do this. ..."). A system prompt does
      not change this. Base just answers. BFCL irrelevance only checks that no call is made, so
      this behaviour is invisible in the reported scores.
    - The cause is the fixed `negatives.reply_templates` text in the training data. A future
      data version could use natural direct answers instead.
    - Demo fix (no retraining): `run_agent(..., direct_fallback=True)`. When the model declines,
      it is asked again with no tools in the prompt, and it then answers normally. The decline
      is kept in `AgentResult.declined` and shown in the UI. This is off by default.

36. **Demo Space: Docker, llama-server and Gradio (2026-12-15).** Source is in `space/`;
    `scripts/build_space.py` bundles it with only the `tle` modules the demo needs.
    - The image is Ubuntu 24.04 plus the official llama.cpp `b13304` Linux CPU build. It picks
      CPU kernels at runtime, which avoids the "illegal instruction" problem from entry 35.
    - There is one `llama-server` per model, and Gradio 6.33 with `mcp==2.3.0`; the two
      resolve together.
    - Each browser session gets its own MCP server per model, so notes never leak between
      visitors or between the two columns.
    - The page shows no benchmark numbers and links to the repo instead, so there are no
      hand-copied numbers.
    - The example prompts were written before looking at either model's answers. They were not
      picked to favour v2.
    - Tokens: uploads use `HF_WRITE_TOKEN`. The Space gets the read-only `HF_TOKEN` as a
      secret, only so it can download the private GGUF repo. `push-adapter` now prefers
      `HF_WRITE_TOKEN`.
    - Model and Space repos are created private. Making them public is the developer's call.

## 2026-12-03: Run order and GPU

14. **Run order changed: base → data/training → tuned → api.** SPEC's Week 1 gate asks for
    `base` and `api` rows. The developer chose to run the paid `api` eval last. The Week 1 gate
    is therefore met with the `base` row alone. The failure map is confirmed against `base` first
    and re-checked when the `api` scores exist. Running `base` first also settles the headroom
    rule before any training time is spent.

15. **All GPU work runs on Kaggle (T4), not the developer's machine.** The local GPU is an RTX 5060
    Laptop with 8 GB. fp16 Qwen3-4B weights alone are ~8 GB, which leaves no room for the KV cache.
    The vLLM version bfcl-eval pins (0.8.5) also predates RTX 50-series support. Data building,
    decontamination, the `api` eval and analysis/report run locally on CPU.

16. **The `same_task` rule over-removes, and we keep it that way.** The first real decontamination
    run removed 646 rows by `same_task`: 4 exact, 8 near-dup, 658 rows in total, 2.4% of the pool.
    `reports/decontamination.md` shows that some of these are false positives. `token_set_ratio`
    scores high when a short BFCL question's words are a subset of the training query, as in
    "Do you know Microsoft?". We accept this: removing a clean row costs little, and missing a
    contaminated one would invalidate the comparison. The final targets were still met with no
    shortfall: 20,000 calls, 3,000 negatives and 1,000 val rows.

17. **On Kaggle, serving runs in a separate Python 3.11 venv built with `uv`.** Kaggle's current
    image ships a Python that vllm 0.8.5 does not support (it needs <3.13). pip reported "No
    matching distribution found for vllm==0.8.5". We keep the pinned, T4-capable vllm 0.8.5 (V0
    engine) instead of moving to a newer vLLM whose T4 support is unverified. The venv lives in
    /tmp, so it is not saved as notebook output.

18. **The headroom rule is applied after training, not before.** The developer confirmed the order
    base → tuned → api. The rule compares `base` with `api`, so it can only be checked once the
    `api` run exists. If `base` single-turn accuracy then lands within 5 points of `api`, that is
    reported as a finding. Switching to Qwen3-1.7B at that point would mean retraining, and that
    needs a separate decision. The `base` dev run is strong: 81.4% overall on 576 cases and 83.7%
    single-turn call accuracy. So the risk is real, and the developer accepted it.

19. **Effective sampling for local models (observed on the first T4 run).** vLLM 0.8.5 raises
    BFCL's temperature 0.001 to its floor of 0.01 and logs a warning. Parameters BFCL does not
    send are taken from the model's `generation_config.json` (top_p 0.8, top_k 20). BFCL's own
    launcher passes no `--generation-config` flag either, so this matches standard BFCL behaviour,
    and it is identical for `base` and `tuned`. We do not override it. At temperature 0.01,
    decoding is near-greedy. The merged `tuned` folder must carry the same
    `generation_config.json`; check this at merge time.

20. **T4 memory fit confirmed (entry 2).** At fp16 with max_model_len 16384, weights take
    7.61 GiB, the KV cache 3.99 GiB, and max concurrency at 16K is 1.77×. The 576-case dev run
    had 0 inference errors and took 27.3 min wall time, including 102 s of vLLM startup.

21. **vLLM runs with `--disable-log-requests`.** This affects logging only. Per-request prompt
    logs made the dev run's vllm.log 20 MB. A full run would push it past GitHub's 100 MB file
    limit. The dev run's log is committed gzipped.

22. **`requirements/train.txt` pins `typer==0.28.0`.** unsloth 2026.11.13 requires typer<0.29.
    The CLI was tested on 0.28.0. The base env keeps 0.29.3.

24. **`base`/`tuned` switched to Qwen3-1.7B with thinking disabled, before any full run.** This
    supersedes entry 18. After seeing the 4B dev scores (entry 18), the developer chose to
    apply the headroom rule's fallback now, without the `api` comparison. The 4B dev run stays
    in `runs/` as a record; it is a dev run, so it never enters the report. The README states
    the switch, as SPEC requires.
    - **Thinking off.** BFCL's `Qwen/Qwen3-1.7B-FC` (QwenFCHandler) ends the prompt with
      `<|im_start|>assistant\n`, so the hybrid model would think. SPEC requires "thinking
      disabled". `tle.bfcl_plugin` registers `Qwen/Qwen3-1.7B-FC-nothink`. It is the same
      ModelConfig, with a QwenFCHandler subclass that appends `<think>\n\n</think>\n\n`, which is
      what Qwen3's chat template emits for `enable_thinking=False`. Decoding and scoring are
      unchanged. BFCL is invoked as `python -m tle.bfcl_entry`, which is BFCL's own CLI after
      registering the key.
    - **Not comparable to the leaderboard.** Numbers for this key are not comparable to BFCL
      leaderboard numbers for `Qwen3-1.7B (FC)`, which run with thinking on.
    - **Training text.** It ends the prompt with the same empty think block. The target is
      rendered exactly as BFCL renders a trailing assistant turn. Response masking starts
      after the block. `tests/test_format_parity.py` checks byte equality against the
      registered handler on 9 categories, on multi-step history, and on training and negative
      targets.
    - **Sampling.** Qwen3-1.7B's `generation_config.json` gives top_p 0.95 and top_k 20.
      vLLM floors temperature at 0.01 (entry 19). This is the same for `base` and `tuned`.
    - **Pin.** `Qwen/Qwen3-1.7B@70d244cc` (HF main, 2026-12-03), Apache-2.0.

25. **Kaggle runs are pushed from the CLI.** `scripts/kaggle_job.py` builds a one-cell notebook
    that clones the repo at a pinned commit, builds the venv and runs `python -m tle ...`.
    It is pushed with `kaggle kernels push --accelerator NvidiaTeslaT4`. `runs.zip` is
    always written, even when a command fails. Training data is the private Kaggle dataset
    `tle-data`, a byte copy of `data/processed/*.jsonl` and `data/manifest.json`; the
    train.jsonl sha256 is checked in the job. No secrets are attached.
    - First Qwen3-1.7B (no thinking) dev run, `runs/20261203_base_5c91773_dev`: 75.9% overall
      on 576 cases (4B: 81.4%), multi_turn_base 3/30, wall time 10.9 min, 0 inference errors.
    - Thinking is confirmed off. Every prompt ends with the empty think block, and none of
      the 786 model outputs contains a think tag.

26. **Warmup is passed as `warmup_steps=0.03`.** The first training smoke run on Kaggle failed:
    transformers 5.17 removed `TrainingArguments.warmup_ratio`. In that version `warmup_steps`
    takes a float in [0, 1) as a ratio of total steps
    (`TrainingArguments.get_warmup_steps`), so the schedule is unchanged. Every other
    SFTConfig keyword was checked against the transformers 5.17.0 and trl 1.15.0 wheels.
    The Kaggle train env resolved torch 2.14.1, xformers 0.0.36 and triton 3.8.0
    (`requirements/train.lock.txt`).

27. **fp16 dtype guard before training, and training on one GPU.** The second smoke run
    (2026-12-04, commit 2616e35) failed at the first optimizer step:
    `"_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`. The model
    was loaded with `dtype=float16` (T4 has no bfloat16), but Unsloth reported 392 trainable
    bfloat16 weights at train start (28 layers × 7 modules × LoRA A/B). fp16 AMP cannot unscale
    bfloat16 gradients. Kaggle's T4 accelerator also exposes two GPUs, and Unsloth's
    multi-GPU checks ran.
    - Before `trainer.train()`, when compute dtype is float16, `align_fp16_dtypes` makes trainable
      weights float32 (fp32 master weights, as Unsloth's own fp16 path does) and frozen bfloat16
      weights / 4-bit compute dtypes float16. The parameter dtype census before and after, plus
      the counts changed, go into run.json (`param_dtypes_before_train`, `fp16_dtype_fixes`).
    - Kaggle training jobs set `CUDA_VISIBLE_DEVICES=0`. The eval jobs already use one GPU.
    - The hyperparameters do not change.

28. **Training ran on Kaggle (2026-12-06, commit 0fe47e2): smoke, full run and merge in one job.**
    - The smoke run passed: 5.81 s/step and 10.09 GB peak VRAM on one T4. The dtype guard
      changed exactly the 392 LoRA weights from bfloat16 to float32, and nothing else.
    - Full run `20261206_tuned_0fe47e2_train`: 1 epoch, 1,438 steps, 2 h 21 min, 10.17 GB peak.
      6 of 23,000 rows were longer than max_seq_len 2048 and were dropped. Val loss went from
      0.0382 at step 200 to 0.0302 at step 1400 and was flat at the end. The best checkpoint
      (step 1400) was loaded at the end. Training was not extended (SPEC: one epoch).
    - **The merge took its 16-bit base weights from `unsloth/Qwen3-1.7B`** (revision 6262b50),
      Unsloth's mirror, not from `Qwen/Qwen3-1.7B` at the pinned revision. Before the tuned
      eval, `scripts/check_merged.py` compares the mirror with the pinned base tensor by tensor,
      checks that only LoRA-target tensors changed in the merged model, and diffs config.json.
      The result goes in `runs/20261206_tuned_0fe47e2_train/merge_check.json`. If the mirror
      differs, the comparison is not weights-only, and that is reported.
    - The merged folder takes generation_config.json and the tokenizer files from the pinned
      base, so vLLM uses the same default sampling for `tuned` as for `base`.

29. **The first tuned eval was invalid and was discarded: the merged config.json had the wrong
    RoPE base for vLLM.** (2026-12-07/08)
    - Kaggle `tle-eval` v4 hung for 7 h in `check_merged.py` (a Hub download stuck at 0%, with no
      timeout). It was cancelled. v5 ran the eval first, with timeouts, and the merge check last.
    - In v5, single-turn generation finished in 27 min (3,491 cases). multi_turn_base did not:
      most cases hit the 16,384-token context limit, the model's outputs were 4,096 tokens of
      repeated `" "`, and generation stopped at 76/200 results until the 5 h timeout.
    - **Cause:** the training stack (transformers 5.17) saved the merged config.json with
      `rope_parameters: {rope_theta: 1000000}` and no top-level `rope_theta`. vLLM 0.8.5 reads
      it with transformers 4.51.3, whose `Qwen3Config` defaults `rope_theta` to 10000. The tuned
      model was served with a RoPE base 100× smaller than in training, which breaks long
      contexts. The config also differed in `bos_token_id`, `pad_token_id`, `layer_types` and
      `unsloth_fixed`.
    - Every v5 output was produced under the wrong RoPE base, so none of it is used, including
      the single-turn results. They are not in `runs/`.
    - **Fix:** `config.json` is now in `COPY_FROM_BASE`, because LoRA does not change the
      architecture. `python -m tle sync-merged <id> [--src <dir>]` applies the copy to existing
      merged weights (on Kaggle, via symlinks to the read-only input). Base files the merged
      folder should not have (`chat_template.jinja`) are removed. Test: `tests/test_merge_sync.py`.
    - Each tuned-eval step runs under `timeout`, so one stuck step cannot use up the 12 h session.

30. **Tuned eval v6 is valid and is the reported `tuned` row (2026-12-09, commit 3c19e5e).**
    - `sync-merged` ran first; the served config.json has `rope_theta: 1000000`. Every step
      finished inside its timeout: full eval, multi_turn repeat 2, latency, merge check.
    - Sanity checks against `base`: no degenerate `" "` outputs; output tokens 349,547 vs 288,205;
      2 inference errors (multi_turn_base_109/112 exceed the 16,384-token context) vs 1.
    - `merge_check.json`: the Unsloth mirror's 310 shared tensors equal the pinned base exactly.
      The mirror and the merged folder also store `lm_head.weight`, which the base omits; the
      config (copied from base) has `tie_word_embeddings: true`, so it is unused. Merged vs base:
      196 tensors differ (28 layers × 7 LoRA targets), 0 non-LoRA tensors changed, config equal.
    - **Outcome (from `reports/results.md`):** single-turn calls are flat overall (McNemar
      p=0.129) with gains on `parallel`, `parallel_multiple` and `live_simple`. Irrelevance and
      multi-turn regress significantly (p<0.001). This is reported as is.
    - **Diagnosis of the multi-turn regression (checked, not assumed):** 194 of 200 tuned
      multi-turn entries hit BFCL's 20-step limit on their first turn, repeating calls such as
      `mkdir`. `data/processed/train.jsonl` has only `user`/`assistant` messages (23,000 each):
      no tool-result turns, so the model never saw an example of answering in text after a tool
      result. With APIGen-MT off (entry 6), this is a known gap in the training data.
    - **Likely cause of the irrelevance regression (a hypothesis, not tested):** 87% of training
      rows end in a call, and the 3,000 negatives pair a query with clearly unrelated tools.
      BFCL's irrelevance cases offer near-miss tools, which the tuned model now calls.

31. **Follow-up run `tuned_v2`: the training data changes, nothing else.** (2026-12-09)
    - The developer asked for a second fine-tune that targets the two regressions in entry 30.
      SPEC allows one setting change per follow-up run. Here that setting is the data mix:
      LoRA settings, learning rate, epochs and seed stay as in `configs/train.yaml`.
    - **New source: ToolACE** (`Team-ACE/ToolACE`, Apache-2.0, pinned revision in
      `configs/data.yaml`). Of 11,300 rows, 10,329 parse. 518 use a different prompt layout,
      248 have no tools and 200 have call strings that do not parse; all are dropped and counted.
      Names with spaces or dots are made valid identifiers (`Market Trends API` →
      `Market_Trends_API`) in both tools and calls. ToolACE's own system text is dropped,
      because BFCL sends none.
    - **Tool-result turns.** 640 ToolACE conversations become 2,677 training rows, one per
      assistant turn. Each row ends at that turn, and only that turn is trained: it alone gets
      the empty think block that response masking keys on, the same prompt BFCL builds at each
      step. Train/val is split by conversation before this expansion. 1,003 of the 3,217 steps
      in the full set answer in text after a tool result, which v1 never saw.
    - **Hard negatives:** 2,500 xLAM queries with the tools their answer calls removed and the
      row's other tools kept. A row is skipped if a kept tool looks like a variant of a removed
      one (name `ratio` ≥ 70 or description `token_set_ratio` ≥ 80).
    - **Mix (train rows):** 14,000 xLAM calls, 1,500 easy negatives, 2,500 hard negatives, 6,000
      ToolACE single-turn rows and 2,677 ToolACE step rows, 26,677 in total. The no-call share
      rises from 13% to 23.5%. Decontamination removed 4 exact, 6 near-dup and 526 same-task.
    - **Selection caveat:** the regressions that motivated this mix were seen on the full test
      categories (entry 30), at category level. No case-level information was used. v2 is one
      pre-planned run, not chosen among several, and both `tuned` and `tuned_v2` are reported.
    - The v1 data stays available: its manifest is `data/manifest.json` at commit 6ab6a55, and the
      v1 files are in the private Kaggle dataset `tle-data`. v2 goes to a new private dataset,
      `tle-data-v2`.

32. **API model switched to `gpt-4o-mini-2024-07-18-FC` (was `gpt-5-mini-2025-08-07-FC`).**
    (2026-12-11) The developer's OpenAI key has limited free credit and they asked for a small,
    cheap model. The first choice, `gpt-4.1-nano-2025-04-14-FC` ($0.10 / $0.40 per M tokens),
    failed on every case of its dev run with "404 - model has been deprecated", and `/v1/models`
    for this key no longer lists it. No tokens were billed; that run was removed from `runs/`.
    gpt-4o-mini ($0.15 / $0.60 per M input/output tokens, from BFCL's model config) is the
    cheapest model the key lists that BFCL supports without reasoning tokens. gpt-5-nano is
    cheaper per input token, but its reasoning tokens are billed as output and are hard to
    predict. The API row is therefore a small, cheap reference, not a frontier model; the
    headline ratio is read with that in mind. Dev subset first, then the full run after the
    developer confirms the projection.
    - Update (2026-12-11): the gpt-4o-mini dev run failed on every case with
      "429 - You have no credits remaining". Nothing was billed, and the run was removed from
      `runs/`. The API row is blocked until the developer adds credit, picks another provider,
      or decides to drop it.

33. **`tuned_v2` full eval is valid and is reported as its own row (2026-12-14, eval commit b479750,
    train run `20261209_tuned_013133c_train`).** This was Kaggle `tle-eval-v2` version 1 on a T4,
    using the same vLLM flags as `base` and `tuned`.
    - Checks: merged `config.json` has `rope_theta` 1000000; 0 inference errors; 0 `loop` failures.
    - `check_merged.py` matches v1: no non-LoRA tensor changed and the config has no differences.
    - The `multi_turn_base` repeat (`_mt2`) and the latency run are included.
    - Against `base`: single-turn call accuracy and multi-turn task success go up. Irrelevance
      detection is still below `base` but far above `tuned`. The v1 multi-turn loops are gone.
      Numbers, CIs and McNemar p-values are in `reports/results.md`.
    - Caveat from entry 31: v2's data change was decided after seeing v1's full results. v2 is
      a follow-up run, not an independent held-out comparison.
    - Report change: the per-category appendix and the fixed/regressed tables now cover every
      paired fine-tuned model (`tuned`, `tuned_v2`), not only `tuned`.
    - The v2 train `run.json` records `git_dirty: true`, as v1's does. The likely cause is the
      data manifest copied into the checkout on Kaggle. Not investigated further.

23. **Failure map checked against the `base` dev run.** 107 failures, 16 distinct error types,
    all mapped, 0 labelled `other`. It stays `provisional` until the `api` and full `base`
    scores are checked as well.

## 2026-12-02: Week 1 scaffolding

1. **Local models: we start vLLM ourselves; BFCL runs with `--skip-server-setup`.**
   bfcl-eval 2026.3.23's launcher (`base_oss_handler.spin_up_local_server`) passes
   `--dtype <handler default = bfloat16>` with no CLI override, and no `--max-model-len`.
   bf16 does not run on T4/V100, and without a context cap vLLM tries to reserve Qwen3's
   262K window and fails to start on 16–24 GB GPUs. `tle.eval.vllm_server` launches vLLM with
   BFCL's exact flags plus `--dtype float16 --max-model-len`. This is the fallback in SPEC "Risks".
   `base` and `tuned` get identical flags.

2. **`max_model_len` = 16384, not 8192.** BFCL's OSS handler requests
   `max_tokens = min(4096, max_position_embeddings - prompt - 2)` = 4096 for Qwen3. vLLM rejects
   any request with prompt + max_tokens > max_model_len. At 8192, every prompt over ~4.1K tokens
   (long `live_multiple` tool lists, later multi-turn steps) would fail and count as a wrong
   answer. At 16384, the fp16 KV cache for one full-length sequence should still fit on a T4 at
   0.9 memory utilization. This is an estimate, not yet run: 36 layers × 8 KV heads × 128 dims ×
   2 × 2 B ≈ 147 KB/token ≈ 2.4 GB at 16K, against ~4 GB left after ~8 GB of weights. Confirm it on
   the first GPU run; vLLM refuses to start if it does not fit. Inference errors are counted per run in `run.json` (`result_counts`) and
   reported in the README.

3. **Added `soundfile` to every requirements file.** `bfcl_eval` imports `qwen_agent`, which
   imports `soundfile` without declaring it; the `bfcl` CLI crashes at import without it.

4. **`requirements/serve.txt` pins `transformers==4.51.3`.** The `oss_eval_vllm` extra pins
   `vllm==0.8.5`, which needs transformers 4.5x. bfcl-eval leaves transformers unpinned, so pip
   would install 5.x. vLLM 0.8.5 supports Qwen3 and T4 (V0 engine).

5. **`requirements/train.txt`** pins unsloth/unsloth_zoo 2026.11.13 and trl/transformers/peft/
   datasets/bitsandbytes/accelerate at versions inside Unsloth's declared ranges (read from its
   wheel metadata: trl ≤ 1.15.0, transformers ≤ 5.17.0, datasets < 5). torch comes from the GPU
   image. The resolved environment is frozen to `requirements/*.lock.txt` on the first GPU run
   (`python -m tle env-report --freeze ...`). GPU-side installs have not been verified on a GPU yet.

6. **APIGen-MT-5k multi-turn slice is OFF by default.** Its license is CC-BY-NC-4.0 (HF card,
   2026-12-02), which would make the published adapter non-commercial. Training mix without it:
   20,000 call rows + 3,000 negatives (13% negatives). The developer decides; flip
   `sources.apigen_mt.enabled` in `configs/data.yaml`.

7. **run_id gets an optional suffix**: `<YYYYMMDD>_<model_key>_<sha7>[_<suffix>]` (`dev`, `mt2`,
   `train`, `smoke`, `latency`, `partN`). Same-day dev/full/repeat runs of one model would otherwise
   collide. Existing folders are never overwritten (`-2`, `-3` appended).

8. **Training text uses BFCL's prompt builder, not the HF chat template.** BFCL formats
   `Qwen/Qwen3-4B-Instruct-2507-FC` prompts with its own string code, and that is the format seen
   at eval. Tools are stored OpenAI-style (`{"type": "function", "function": {...}}`). The schema
   inside uses BFCL's Python dialect (`"dict"`, `"float"`) plus BFCL's
   " Note that the provided function is in Python 3 syntax." hint, so the rendered tool block
   matches eval time. The final assistant turn is rendered as history (no empty `<think>`
   block); at eval the model's turn starts right after `<|im_start|>assistant\n`.

9. **`configs/failure_map.yaml` is pre-filled from the bfcl_eval checker source** (every
   `error_type` literal, enforced by `tests/test_failure_map.py`). Its status is `provisional`
   until `python -m tle failures dump-error-types` confirms it against the real `base` and `api`
   score files, as SPEC requires.
   - `no_call` cannot be read from the error type alone: Qwen plain text decodes to `[]`, which
     BFCL scores as `wrong_count`. The rule is that an empty decode on a call category is `no_call`.
   - `simple_function_checker:missing_optional` → `missing_required_arg` (the ground truth needs
     the parameter).
   - `multi_turn:inference_error` (failed API call / context overflow) → `other`, with the
     reason kept as `inference_error`.

10. **McNemar is the exact (binomial) test**, two-sided, on discordant pairs.

11. **Dev subset includes optional categories only when `run_optional: true`.**

12. **Model-card link**: the repo URL is filled in when the public repo exists.

13. **Base weights revision**: `vllm serve <hf_id>` and BFCL's tokenizer load `main`, so the eval
    run records the snapshot sha actually used (`hf_snapshot_sha`) and whether it matches the pin
    in `configs/models.yaml`. Training pins the revision explicitly.
