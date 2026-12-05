"""Tests for dataset and evaluation metrics (Steps 9 & 10)."""
import json
import pytest
from helpers import NOSLEEP
from orca_ai.fake_provider import FakeLLMProvider
from orca_ai.prompts import build_prompt
from orca_ai.schema import TIERS
from triage_eval.dataset import CASES
from triage_eval.metrics import (
    agreement,
    compute_metrics,
    confusion,
    critical_fn,
    high_plus_recall,
    loss,
    triage_direction,
)


def _r(gold: str, pred: str, failsafe: bool = False, **kw) -> dict:
    """Build a minimal metric-input result dict for unit tests."""
    base = {
        "seed": 0,
        "case_id": "C01",
        "gold": gold,
        "pred": pred,
        "failsafe": failsafe,
        "failsafe_reason": None,
        "served_by": "orca-primary",
        "used_fallback": False,
        "fallback_calls": 0,
        "retry_happened": False,
        "responses": 1,
        "input_tokens": 100,
        "output_tokens": 18,
        "cost_nano": 0,
        "wasted_cost_nano": 0,
        "fallback_cost_nano": 0,
        "fallback_cost_at_primary_rates_nano": 0,
    }
    base.update(kw)
    return base


def test_dataset_contract() -> None:
    """Verify Appendix A dataset has 10 unique cases and 2 Critical notes."""
    assert len(CASES) == 10
    assert len({c["id"] for c in CASES}) == 10
    crit_ids = [c["id"] for c in CASES if c["gold"] == "Critical"]
    assert crit_ids == ["C03", "C06"]
    assert all(c["gold"] in TIERS for c in CASES)


def test_agreement_and_confusion() -> None:
    """Verify exact agreement and confusion matrix cell placement."""
    res = [_r("Low", "Low"), _r("Low", "Low"), _r("High", "High"), _r("Low", "High")]
    assert agreement(res) == 0.75
    mat = confusion(res)
    assert mat[0][0] == 2
    assert mat[0][2] == 1
    assert mat[2][2] == 1


def test_critical_fn_strict_and_lenient() -> None:
    """Verify strict vs lenient Critical false-negative counts."""
    assert critical_fn([_r("Critical", "Critical"), _r("Critical", "High")], lenient=False) == (1, 2)
    res2 = [_r("Critical", "Critical"), _r("Critical", "High", failsafe=True)]
    assert critical_fn(res2, lenient=False) == (1, 2)
    assert critical_fn(res2, lenient=True) == (0, 1)


def test_high_plus_recall_and_triage_direction() -> None:
    """Verify High+ recall and under/over-triage counts."""
    res = [_r("High", "Medium"), _r("Critical", "High"), _r("High", "High"), _r("Low", "High")]
    rate, hits, tot = high_plus_recall(res)
    assert (hits, tot) == (2, 3)
    assert rate == pytest.approx(2 / 3)

    under, over = triage_direction(
        [_r("High", "Low"), _r("Low", "Medium"), _r("Low", "Critical"), _r("Medium", "Medium")]
    )
    assert (under, over) == (1, 2)


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ("High", "Low", 10),
        ("Medium", "Low", 5),
        ("Low", "Medium", 1),
        ("Critical", "High", 20),
        ("Critical", "Low", 60),
        ("Low", "Low", 0),
        ("Low", "Critical", 3),
    ],
)
def test_loss_weights(gold: str, pred: str, expected: int) -> None:
    """Verify asymmetric weighted loss function."""
    assert loss(gold, pred) == expected


def test_fallback_savings_and_empty_denominators() -> None:
    """Verify counterfactual fallback savings and zero-denominator safety."""
    m = compute_metrics([_r("Low", "Low", fallback_cost_nano=87_000, fallback_cost_at_primary_rates_nano=630_000)])
    assert m["fallback_savings_nano"] == 543_000
    assert m["critical_fn_strict_rate"] == 0.0
    assert m["high_plus_recall"] == 0.0


def test_sanity_values_with_no_noise() -> None:
    """Verify v1 and v2 baseline metrics against real FakeLLMProvider with 0 noise."""
    p = FakeLLMProvider("orca-primary", 0.0, 0.0, sleep=NOSLEEP)
    for version, exp in (
        ("v1", {"agr": 0.5, "under": 2, "over": 3, "hp": 0.75, "loss": 1.8}),
        ("v2", {"agr": 0.7, "under": 0, "over": 3, "hp": 1.0, "loss": 0.3}),
    ):
        res = []
        for c in CASES:
            pred = json.loads(p.complete(*build_prompt(version, c["note"])).text)["urgency_tier"]
            res.append(_r(c["gold"], pred))
        m = compute_metrics(res)
        assert m["agreement"] == pytest.approx(exp["agr"])
        assert m["under_triage_count"] == exp["under"]
        assert m["over_triage_count"] == exp["over"]
        assert m["high_plus_recall"] == pytest.approx(exp["hp"])
        assert m["loss_mean"] == pytest.approx(exp["loss"])
        assert m["critical_fn_strict_count"] == 0
