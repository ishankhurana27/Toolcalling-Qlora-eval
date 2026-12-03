from tle import bfcl as B
from tle.config import required_categories
from tle.eval.dev_subset import build_dev_subset, sample_ids
from tle.eval.latency_bench import allocate, percentile, select_latency_cases
from tle.eval.run_bfcl import build_evaluate_cmd, build_generate_cmd
from tle.eval.vllm_server import vllm_serve_cmd


def test_sample_ids_min_and_fraction():
    ids = [f"c_{i}" for i in range(400)]
    s = sample_ids(ids, 0.15, 10, 42)
    assert len(s) == 60 and s == sample_ids(ids, 0.15, 10, 42)
    assert len(sample_ids([f"c_{i}" for i in range(16)], 0.15, 10, 42)) == 10
    assert len(sample_ids(["c_0", "c_1"], 0.15, 10, 42)) == 2


def test_dev_subset_against_installed_bfcl():
    sub = build_dev_subset(required_categories())
    assert set(sub) == set(required_categories())
    assert sub["live_parallel"] and len(sub["live_parallel"]) == 10
    assert len(sub["live_multiple"]) == 158
    assert all(i.startswith(c) for c, ids in sub.items() for i in ids)


def test_generate_cmd_local_never_sets_sampling():
    cmd = build_generate_cmd("Qwen/Qwen3-4B-Instruct-2507-FC", ["simple_python", "multiple"], "runs/x/result",
                             kind="local", local_model_path="artifacts/merged/r1")
    s = " ".join(cmd)
    assert "--temperature" not in s
    assert "--skip-server-setup" in cmd and "--backend vllm" in s
    assert "--local-model-path artifacts/merged/r1" in s and "--test-category simple_python,multiple" in s
    assert "--run-ids" not in cmd


def test_generate_cmd_api_dev():
    cmd = build_generate_cmd("gpt-5-mini-2025-08-07-FC", ["simple_python"], "runs/x/result", kind="api",
                             num_threads=4, dev=True, include_input_log=True)
    assert cmd[cmd.index("--num-threads") + 1] == "4"
    assert "--run-ids" in cmd and "--include-input-log" in cmd and "--backend" not in cmd


def test_evaluate_cmd():
    cmd = build_evaluate_cmd("k", ["a"], "runs/x/result", "runs/x/score", partial=True)
    assert cmd[-1] == "--partial-eval" and "--score-dir" in cmd


def test_cli_flags_exist_in_installed_bfcl():
    import inspect

    B.bfcl()
    from bfcl_eval.__main__ import evaluate, generate

    gen = set(inspect.signature(generate).parameters)
    ev = set(inspect.signature(evaluate).parameters)
    assert {"model", "test_category", "result_dir", "backend", "num_gpus", "gpu_memory_utilization",
            "skip_server_setup", "local_model_path", "run_ids", "include_input_log", "num_threads"} <= gen
    assert {"model", "test_category", "result_dir", "score_dir", "partial_eval"} <= ev


def test_vllm_cmd_has_fp16_and_max_len():
    cmd = vllm_serve_cmd("Qwen/Qwen3-4B-Instruct-2507", dtype="float16", max_model_len=16384, port=1053,
                         gpu_memory_utilization=0.9, num_gpus=1)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"]
    assert cmd[cmd.index("--dtype") + 1] == "float16" and cmd[cmd.index("--max-model-len") + 1] == "16384"
    assert "--disable-log-requests" in cmd


def test_latency_selection():
    assert sum(allocate({"a": 400, "b": 16, "c": 1053}, 200).values()) == 200
    assert allocate({"a": 400, "b": 16, "c": 1053}, 200)["b"] >= 1
    sel = select_latency_cases({"a": [f"a_{i}" for i in range(50)], "b": [f"b_{i}" for i in range(50)]}, 20, 42)
    assert {k: len(v) for k, v in sel.items()} == {"a": 10, "b": 10}
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
