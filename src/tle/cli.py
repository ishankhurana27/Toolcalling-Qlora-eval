"""`python -m tle <command>`. The Makefile is only a thin wrapper around these."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help="toolcall-lora-eval pipeline")
failures_app = typer.Typer(no_args_is_help=True, help="Failure-taxonomy utilities")
app.add_typer(failures_app, name="failures")


@app.callback()
def _setup(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _cats(categories: str | None) -> list[str] | None:
    return [c.strip() for c in categories.split(",") if c.strip()] if categories else None


# ---------------- data ----------------

@app.command()
def data(skip_download: bool = typer.Option(False, help="Use files already in data/raw/")) -> None:
    """Download, normalize and mix training data into data/interim/pool.jsonl."""
    from tle.data.build_sft import build_pool
    from tle.data.download import download_sources

    if not skip_download:
        download_sources()
    typer.echo(json.dumps(build_pool(), indent=2))


@app.command()
def decontam() -> None:
    """Remove BFCL overlaps, write reports/decontamination.md, train/val.jsonl and data/manifest.json."""
    from tle import bfcl as B
    from tle.config import load_config, repo_path
    from tle.data.build_sft import finalize, read_jsonl
    from tle.data.decontaminate import build_bfcl_index, decontaminate, write_report

    cfg = load_config("data")
    pool = read_jsonl(repo_path(cfg["paths"]["interim"]) / "pool.jsonl")
    index = build_bfcl_index(B.bfcl_data_dir())
    kept, summary = decontaminate(pool, index, cfg["decontamination"], seed=cfg["seed"])
    mt_cfg = cfg["decontamination"].get("mcp_transfer")
    if mt_cfg:  # v3: keep the MCP transfer test out of training (DECISIONS.md 41)
        from tle.data.decontaminate import remove_transfer_overlap
        from tle.mcp_demo.transfer import load_tasks

        _, tasks = load_tasks(repo_path(mt_cfg["tasks_file"]))
        kept, mt = remove_transfer_overlap(kept, [q for t in tasks for q in t.turns],
                                           float(mt_cfg["token_sort_ratio_threshold"]))
        summary["mcp_transfer"] = mt
        summary["removed_by_rule"]["mcp_transfer"] = mt["removed"]
        summary["rows_kept"] = len(kept)
    summary["bfcl_eval_version"] = B.bfcl_version()
    write_report(summary, repo_path(cfg["paths"]["report"]), B.bfcl_version())
    manifest = finalize(kept, summary)
    typer.echo(json.dumps({"removed": summary["removed_by_rule"], "train": manifest["row_counts"]["train"],
                           "val": manifest["row_counts"]["val"]}, indent=2))


@app.command("distill-plain")
def distill_plain_cmd(
    limit: int | None = typer.Option(None, help="Only the first N prompts (smoke test)"),
    concurrency: int = typer.Option(16, help="Parallel requests to vLLM"),
) -> None:
    """GPU: answer oasst1 prompts with the base model -> plain_answers.jsonl (tuned_v3 data)."""
    from tle.data.distill import distill_plain

    typer.echo(json.dumps(distill_plain(limit=limit, concurrency=concurrency), indent=2))


# ---------------- train ----------------

@app.command()
def train(smoke: bool = typer.Option(False, help="50 steps on 500 rows; records s/step and peak VRAM"),
          resume: str | None = typer.Option(None, help="Resume this training run_id from its checkpoints"),
          learning_rate: float | None = typer.Option(None, help="Follow-up override (one setting per run)"),
          lora_r: int | None = typer.Option(None, help="Follow-up override (one setting per run)")) -> None:
    """QLoRA training from configs/train.yaml (Linux GPU)."""
    from tle.train.train_qlora import train as _train

    overrides: dict = {}
    if learning_rate is not None:
        overrides["learning_rate"] = learning_rate
    if lora_r is not None:
        from tle.config import load_config

        overrides["lora"] = {**load_config("train")["lora"], "r": lora_r}
    run_dir = _train(smoke=smoke, resume=resume is not None, run_id=resume, overrides=overrides)
    typer.echo(str(run_dir))


@app.command()
def merge(train_run_id: str) -> None:
    """Merge the adapter into fp16 weights under artifacts/merged/<train_run_id>."""
    from tle.train.merge_adapter import merge as _merge

    typer.echo(str(_merge(train_run_id)))


@app.command("sync-merged")
def sync_merged(train_run_id: str,
                src: str | None = typer.Option(None, help="Existing merged folder to link from (e.g. a Kaggle input)")) -> None:
    """Copy the base config/tokenizer/generation files into existing merged weights."""
    from pathlib import Path

    from tle.train.merge_adapter import sync_merged as _sync

    typer.echo(str(_sync(train_run_id, Path(src) if src else None)))


@app.command("model-card")
def model_card(train_run_id: str) -> None:
    """Write the Hub model card into the adapter folder."""
    from tle.report.model_card import write_model_card

    typer.echo(str(write_model_card(train_run_id)))


@app.command("push-adapter")
def push_adapter(train_run_id: str, repo_id: str = typer.Option(..., help="<hf-user>/<name>"),
                 public: bool = typer.Option(False, help="Create the repo public (default private)"),
                 yes: bool = typer.Option(False, "--yes", help="Confirm the upload")) -> None:
    """Upload the adapter (not merged weights) to the Hugging Face Hub."""
    if not yes:
        typer.echo(f"Would upload artifacts/adapters/{train_run_id} to {repo_id} ({'public' if public else 'private'}). "
                   "Re-run with --yes to confirm.")
        raise typer.Exit(1)
    from tle.train.merge_adapter import push_adapter as _push

    typer.echo(_push(train_run_id, repo_id, private=not public))


# ---------------- eval ----------------

@app.command("dev-subset")
def dev_subset() -> None:
    """Write test_case_ids_to_generate.json (15% per category, min 10, seed 42)."""
    from tle.eval.dev_subset import build_dev_subset, write_dev_subset

    subset = build_dev_subset()
    path = write_dev_subset(subset)
    typer.echo(f"{path}: {sum(len(v) for v in subset.values())} cases "
               + json.dumps({k: len(v) for k, v in subset.items()}))


@app.command("eval")
def eval_(model: str = typer.Option(..., "--model", help="base | tuned | api | ref"),
          dev: bool = typer.Option(False, help="Dev subset only (smoke tests / follow-up screening)"),
          categories: str | None = typer.Option(None, help="Comma list; default: all required"),
          repeat: int = typer.Option(1, help="Repeat index, e.g. 2 for the second multi_turn_base run"),
          tag: str | None = typer.Option(None, help="Run-id suffix to split long runs, e.g. part2"),
          label: str | None = typer.Option(None, help="Report label, e.g. tuned_v2 for a follow-up run"),
          local_model_path: str | None = typer.Option(None, help="Merged weights for tuned"),
          train_run_id: str | None = typer.Option(None, help="Training run behind these weights"),
          yes: bool = typer.Option(False, "--yes", help="Confirm a paid API run"),
          dry_run: bool = typer.Option(False, help="Validate everything, run nothing")) -> None:
    """BFCL generate + evaluate for one model key into runs/<run_id>/."""
    from tle.eval.run_bfcl import run_eval

    out = run_eval(model, dev=dev, categories=_cats(categories), tag=tag, label=label, repeat=repeat,
                   local_model_path=local_model_path, train_run_id=train_run_id, yes=yes, dry_run=dry_run)
    if out:
        typer.echo(str(out))


@app.command()
def latency(model: str = typer.Option(..., "--model"),
            local_model_path: str | None = typer.Option(None),
            label: str | None = typer.Option(None),
            yes: bool = typer.Option(False, "--yes", help="Confirm paid API requests")) -> None:
    """p50/p95 latency at concurrency 1 and throughput at 16 on 200 fixed cases."""
    from tle.eval.latency_bench import run_latency

    out = run_latency(model, local_model_path=local_model_path, label=label, yes=yes)
    if out:
        typer.echo(str(out))


@app.command("project-cost")
def project_cost(model: str = typer.Option("api", "--model")) -> None:
    """Full-run API cost projection from the latest dev run."""
    from tle.eval.run_bfcl import project_api_cost

    typer.echo(json.dumps(project_api_cost(model), indent=2))


# ---------------- analysis / report ----------------

@app.command()
def analyze() -> None:
    """Metrics, cost and failure labels from runs/ -> reports/analysis.json, reports/cases.csv."""
    from tle.analysis.analyze import analyze as _analyze

    out = _analyze()
    typer.echo(json.dumps({m: {g: a["acc"] for g, a in d["aggregates"].items()} for m, d in out["models"].items()}, indent=2))
    for w in out["warnings"]:
        typer.echo(f"WARNING: {w}")


@app.command()
def report() -> None:
    """Tables, figures, failure samples and the README results block."""
    from tle.report.build_readme import build_report

    typer.echo(json.dumps(build_report(), indent=2))


@app.command()
def reproduce() -> None:
    """analyze + report from committed runs. No GPU, no API calls."""
    analyze()
    report()


@failures_app.command("dump-error-types")
def dump_error_types() -> None:
    """List every distinct BFCL error_type in the selected runs; flag unmapped ones."""
    from tle.analysis.analyze import select_runs
    from tle.analysis.failures import error_type_inventory, write_error_type_report

    sel = select_runs()["primary"]
    pairs = sorted({(label, str(d)) for label, by in sel.items() for d, _ in by.values()})
    inv = error_type_inventory([(label, Path(d)) for label, d in pairs])
    path, unmapped = write_error_type_report(inv)
    typer.echo(f"{path}; unmapped: {unmapped or 'none'}")


@failures_app.command("handcheck")
def handcheck(n: int = 50) -> None:
    """Sample labels into reports/handcheck.csv for manual verification (fill `human_label`)."""
    import pandas as pd

    from tle.analysis.failures import handcheck_sample
    from tle.config import REPORTS_DIR

    path = REPORTS_DIR / "handcheck.csv"
    if path.exists():
        typer.echo(f"{path} exists; not overwriting a hand-checked file.")
        raise typer.Exit(1)
    handcheck_sample(pd.read_csv(REPORTS_DIR / "cases.csv"), n).to_csv(path, index=False)
    typer.echo(str(path))


# ---------------- MCP demo ----------------

@app.command("mcp-server")
def mcp_server() -> None:
    """Run the demo MCP server (tle-demo-tools) over stdio."""
    from tle.mcp_demo.server import main

    main()


@app.command("mcp-ask")
def mcp_ask(
    query: str = typer.Argument(..., help="What to ask the model"),
    gguf: Path | None = typer.Option(None, help="Local GGUF file (llama-cpp-python backend)"),
    base_url: str | None = typer.Option(None, help="OpenAI-compatible server, e.g. http://localhost:8000/v1"),
    model: str = typer.Option("tuned", help="Model name on that server"),
    server_cmd: str | None = typer.Option(
        None, help="Launch this MCP server over stdio instead of the built-in one, e.g. 'npx -y some-mcp'"),
    max_steps: int = typer.Option(6),
    direct_fallback: bool = typer.Option(
        False, help="If the model declines because no tool fits, ask it again without tools"),
    system_prompt: bool = typer.Option(
        False, help="Send the system prompt from configs/data.yaml (the one tuned_v3 trained with)"),
) -> None:
    """Let the model answer QUERY using an MCP server's tools; prints every tool call and result."""
    import shlex
    import sys

    from mcp import StdioServerParameters

    from tle.mcp_demo.agent import ask, default_system_prompt
    from tle.mcp_demo.backends import LlamaCppBackend, OpenAICompletionsBackend

    if (gguf is None) == (base_url is None):
        raise typer.BadParameter("pass exactly one of --gguf or --base-url")
    backend = LlamaCppBackend(str(gguf)) if gguf else OpenAICompletionsBackend(base_url, model)
    if server_cmd:
        cmd = shlex.split(server_cmd)
        server = StdioServerParameters(command=cmd[0], args=cmd[1:])
    else:
        server = StdioServerParameters(command=sys.executable, args=["-m", "tle.mcp_demo.server"])
    res = ask(server, backend, query, max_steps=max_steps, direct_fallback=direct_fallback,
              system_prompt=default_system_prompt() if system_prompt else None)
    for s in res.tool_steps:
        typer.echo(f"→ {s.name}({json.dumps(s.arguments, ensure_ascii=False)})")
        typer.echo(f"  {'ERROR ' if s.is_error else ''}{s.result}")
    if res.declined:
        typer.echo(f"(declined with tools: {res.declined!r}; answered without tools)")
    typer.echo(f"[{res.stop_reason}] {res.answer if res.answer is not None else ''}")


# ---------------- environment ----------------

@app.command("check-bfcl")
def check_bfcl() -> None:
    """Verify model keys, categories and case counts in configs/ against the installed bfcl-eval."""
    from tle import bfcl as B
    from tle.config import all_eval_categories, load_config
    from tle.eval.run_bfcl import assert_category_counts

    B.assert_bfcl_version()
    keys = B.supported_model_keys()
    models = load_config("models")
    bad = {k: v["bfcl_key"] for k, v in models.items() if "bfcl_key" in v and v["bfcl_key"] not in keys}
    counts = assert_category_counts(list(all_eval_categories(include_optional=True)))
    typer.echo(json.dumps({"bfcl_eval": B.bfcl_version(), "unknown_model_keys": bad,
                           "category_counts": counts, "required_total": sum(load_config("eval")["required_categories"].values()),
                           "default_temperature": B.default_temperature()}, indent=2))
    if bad:
        raise typer.Exit(1)


@app.command("env-report")
def env_report(freeze: Path | None = typer.Option(None, help="Also write `pip freeze` to this file")) -> None:
    """Append Python / package / CUDA / driver versions to RESULTS_ENV.md."""
    import subprocess
    import sys

    from tle.config import REPO_ROOT
    from tle.runinfo import base_run_record

    rec = base_run_record("env", "env")
    block = ["", f"## {rec['created_utc']} · {rec['platform']}", "",
             f"- Python {rec['python']}, git {rec['git_sha']}",
             f"- GPU: {json.dumps(rec['gpu']) if rec['gpu'] else 'none'}",
             "- Packages: " + ", ".join(f"{k}=={v}" for k, v in rec["packages"].items() if v), ""]
    with (REPO_ROOT / "RESULTS_ENV.md").open("a", encoding="utf-8") as f:
        f.write("\n".join(block))
    if freeze:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        freeze.write_text(out, encoding="utf-8")
    typer.echo("\n".join(block))


if __name__ == "__main__":
    app()
