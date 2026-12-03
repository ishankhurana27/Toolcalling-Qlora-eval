import math

import numpy as np
import pandas as pd
import pytest

from tle.analysis import cost as C
from tle.analysis.metrics import (
    aggregate,
    bootstrap_ci,
    function_and_argument_accuracy,
    mcnemar_exact,
    paired,
    steps_per_task,
)


def _df(rows):
    return pd.DataFrame(rows, columns=["id", "category", "passed", "label", "n_steps", "n_gt_calls"])


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)


def test_bootstrap_ci_deterministic_and_brackets_mean():
    x = np.array([1] * 70 + [0] * 30)
    lo, hi = bootstrap_ci(x, 1000, 42)
    assert (lo, hi) == bootstrap_ci(x, 1000, 42)
    assert lo < 0.7 < hi and lo > 0.55 and hi < 0.85
    assert bootstrap_ci(np.ones(10)) == (1.0, 1.0)


def test_aggregate_is_case_weighted():
    rows = [(f"a{i}", "a", i < 90, None, None, None) for i in range(100)] + \
           [(f"b{i}", "b", i < 1, None, None, None) for i in range(10)]
    a = aggregate(_df(rows), ["a", "b", "missing_cat"])
    assert a["acc"] == pytest.approx(91 / 110)  # not (0.9 + 0.1) / 2
    assert a["n"] == 110 and a["missing"] == ["missing_cat"]


def test_paired_counts():
    base = _df([("1", "c", True, None, None, None), ("2", "c", False, None, None, None),
                ("3", "c", False, None, None, None), ("4", "c", True, None, None, None)])
    tuned = _df([("1", "c", False, None, None, None), ("2", "c", True, None, None, None),
                 ("3", "c", True, None, None, None), ("4", "c", True, None, None, None)])
    p = paired(base, tuned, ["c"])
    assert (p["fixed"], p["regressed"], p["n_pairs"]) == (2, 1, 4)
    assert p["delta"] == pytest.approx(0.25)
    assert p["p"] == pytest.approx(mcnemar_exact(1, 2))


def test_function_and_argument_accuracy():
    df = _df([("1", "c", True, None, None, None), ("2", "c", False, "wrong_arg_value", None, None),
              ("3", "c", False, "wrong_function", None, None), ("4", "c", False, "no_call", None, None)])
    r = function_and_argument_accuracy(df, ["c"])
    assert r["function_selection"] == pytest.approx(0.5)
    assert r["argument"] == pytest.approx(0.5)


def test_steps_per_task():
    df = _df([("1", "multi_turn_base", True, None, 4, 4), ("2", "multi_turn_base", False, "loop", 10, 5)])
    s = steps_per_task(df)
    assert s["passed"]["mean_steps"] == 4 and s["failed"]["mean_steps"] == 10
    assert s["all"]["ratio_to_gt"] == pytest.approx(1.5)


PRICING = {"api": {"m": {"input_usd_per_mtok": 0.25, "output_usd_per_mtok": 2.0, "as_of": "x", "source": "y"}},
           "gpu": {"NVIDIA L4": {"usd_per_hr": 0.8}, "Tesla T4": {"usd_per_hr": None}}}


def test_api_cost():
    cases = pd.DataFrame({"input_tokens": [1_000_000, 1_000_000], "output_tokens": [500_000, 0]})
    c = C.api_cost(cases, C.api_price(PRICING, "m"))
    assert c["usd_total"] == pytest.approx(0.5 + 1.0)
    assert c["usd_per_1k"] == pytest.approx(1.5 / 2 * 1000)


def test_local_and_training_cost_and_break_even():
    c = C.local_cost([{"wall_time_s": 3600, "n_cases": 1000, "gpu_name": "NVIDIA L4", "gpu_count": 1},
                      {"wall_time_s": 1800, "n_cases": 1000, "gpu_name": "NVIDIA L4", "gpu_count": 1}], PRICING)
    assert c["usd_total"] == pytest.approx(1.2) and c["usd_per_1k"] == pytest.approx(0.6)
    t = C.training_cost({"wall_time_s": 7200, "gpu": {"name": "NVIDIA L4"}}, PRICING)
    assert t["usd"] == pytest.approx(1.6)
    assert C.break_even_cases(1.6, 0.0006, 0.0016) == pytest.approx(1600)
    assert C.break_even_cases(1.6, 0.002, 0.001) is None
    with pytest.raises(C.MissingPrice):
        C.gpu_price(PRICING, "Tesla T4")
    with pytest.raises(C.MissingPrice):
        C.api_price(PRICING, "unknown")
    assert not math.isnan(c["gpu_hours"])
