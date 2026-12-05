"""Exact deterministic regression numbers over 100 seeds (Step 11.4 + review fixes)."""
import pytest
from triage_eval.metrics import compute_metrics
from triage_eval.runner import run_eval, run_reliability_sweep


def test_exact_numbers_v1() -> None:
    """Verify exact deterministic v1 eval numbers over range(100)."""
    m = compute_metrics(run_eval("v1", range(100), max_attempts=3))
    assert m["cases"] == 1000
    assert m["agreement"] == 0.5
    assert m["failsafe_count"] == 0
    assert m["retry_count"] == 51
    assert m["fallback_calls"] == 2
    assert m["fallback_served_count"] == 0
    assert m["total_cost_nano"] == 607_386_000
    assert m["mean_input_tokens"] == pytest.approx(110.102)
    assert m["wasted_cost_nano"] == 23_643_000
    assert m["fallback_cost_nano"] == 150_000
    assert m["fallback_savings_nano"] == 870_000


def test_exact_numbers_v2() -> None:
    """Verify exact deterministic v2 eval numbers over range(100)."""
    m = compute_metrics(run_eval("v2", range(100), max_attempts=3))
    assert m["cases"] == 1000
    assert m["agreement"] == 0.7
    assert m["failsafe_count"] == 0
    assert m["retry_count"] == 51
    assert m["fallback_calls"] == 2
    assert m["fallback_served_count"] == 0
    assert m["total_cost_nano"] == 1_198_117_500
    assert m["mean_input_tokens"] == pytest.approx(307.325)
    assert m["wasted_cost_nano"] == 52_474_500
    assert m["fallback_cost_nano"] == 337_500
    assert m["fallback_savings_nano"] == 1_807_500


def test_exact_reliability_sweep_v1() -> None:
    """Verify exact deterministic reliability sweep numbers for max_attempts 1, 2, 3."""
    sweep = run_reliability_sweep("v1", range(100), attempts_list=(1, 2, 3))
    assert [(s["max_attempts"], s["fallback_calls"], s["fallback_served_count"], s["failsafe_count"], s["retry_count"], s["total_cost_nano"]) for s in sweep] == [
        (1, 179, 143, 3, 70, 533_165_500),
        (2, 26, 17, 2, 54, 597_845_000),
        (3, 2, 0, 0, 51, 607_386_000),
    ]
