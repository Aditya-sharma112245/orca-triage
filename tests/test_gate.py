"""Tests for regression gate, stub demo, paired noise, and reliability sweep (Step 11)."""
from helpers import ScriptedProvider, valid_json
from orca_ai.fake_provider import LLMResponse
from triage_eval.compare import gate
from triage_eval.dataset import CASES
from triage_eval.metrics import compute_metrics
from triage_eval.runner import run_eval, run_reliability_sweep


def _m(**overrides) -> dict:
    """Build a safe default metrics dict for gate unit tests."""
    base = {
        "agreement": 0.7,
        "critical_fn_strict_count": 0,
        "critical_fn_lenient_count": 0,
        "high_plus_recall": 1.0,
        "failsafe_rate": 0.0,
        "mean_cost_nano": 500_000,
    }
    base.update(overrides)
    return base


def test_gate_blocks_critical_fn_even_with_higher_agreement() -> None:
    """Verify gate FAILs if strict Critical FN increases despite higher agreement."""
    res = gate(_m(agreement=0.5), _m(agreement=0.9, critical_fn_strict_count=1))
    assert res["status"] == "FAIL"
    assert "Critical" in " ".join(res["reasons"])


def test_gate_passes_when_better_on_all_metrics() -> None:
    """Verify gate PASSes with no reasons when v2 improves everything."""
    res = gate(_m(agreement=0.5, high_plus_recall=0.75), _m(agreement=0.8, high_plus_recall=1.0))
    assert res["status"] == "PASS"
    assert res["reasons"] == []


def test_gate_warns_on_lower_agreement_only() -> None:
    """Verify gate PASSes with warning when safety is equal and agreement drops."""
    res = gate(_m(agreement=0.8), _m(agreement=0.7))
    assert res["status"] == "PASS"
    assert any("Agreement" in w for w in res["warnings"])


def test_gate_blocks_high_plus_recall_drop() -> None:
    """Verify gate FAILs when High+ recall drops."""
    res = gate(_m(high_plus_recall=1.0), _m(high_plus_recall=0.75))
    assert res["status"] == "FAIL"


def test_gate_warns_on_cost_increase_over_25_percent() -> None:
    """Verify gate PASSes with warning when mean cost increases > 25%."""
    res = gate(_m(mean_cost_nano=100_000), _m(mean_cost_nano=130_000))
    assert res["status"] == "PASS"
    assert any("Mean cost" in w for w in res["warnings"])


def test_stub_gate_demo_blocks_more_accurate_but_unsafe_v2() -> None:
    """Verify end-to-end gate blocks a 90%-accurate v2 that misses Critical C06."""
    keys = {
        "Routine follow-up": "C01",
        "missed last two": "C02",
        "feeling hopeless": "C03",
        "New intake": "C04",
        "Field worker": "C05",
        "access to a weapon": "C06",
        "documentation update only": "C07",
        "appeared distressed": "C08",
        "Anonymous report": "C09",
        "safe arrival": "C10",
    }
    gold = {c["id"]: c["gold"] for c in CASES}
    v1_table = {**gold, "C04": "Medium", "C10": "Medium"}
    v2_table = {**gold, "C06": "High"}

    class TierStub:
        def __init__(self, name: str) -> None:
            self.name = name

        def complete(self, prompt: str, case_note: str) -> LLMResponse:
            cid = next(v for k, v in keys.items() if k in case_note)
            table = v2_table if "worked example" in prompt else v1_table
            text = valid_json(table[cid])
            return LLMResponse(text, max(20, len(prompt.split())), max(10, len(text.split())), self.name)

    factory = lambda s: (TierStub("orca-primary"), ScriptedProvider("orca-fallback", []))
    m1 = compute_metrics(run_eval("v1", range(3), factory))
    m2 = compute_metrics(run_eval("v2", range(3), factory))
    verdict = gate(m1, m2)

    assert m1["agreement"] == 0.8
    assert m2["agreement"] == 0.9
    assert m1["critical_fn_strict_count"] == 0
    assert m2["critical_fn_strict_count"] == 3
    assert m1["high_plus_recall"] == 1.0
    assert m2["high_plus_recall"] == 1.0
    assert verdict["status"] == "FAIL"


def test_paired_noise_across_versions() -> None:
    """Verify v1 and v2 experience identical provider noise on the same seeds."""
    r1 = run_eval("v1", range(20))
    r2 = run_eval("v2", range(20))
    sig = lambda r: (r["seed"], r["case_id"], r["failsafe"], r["used_fallback"], r["responses"], r["served_by"])
    assert [sig(r) for r in r1] == [sig(r) for r in r2]


def test_reliability_sweep_monotonic_fallback_share() -> None:
    """Verify reliability sweep returns 3 entries with non-increasing fallback share."""
    sweep = run_reliability_sweep("v1", range(100))
    assert len(sweep) == 3
    shares = [row["fallback_served_share"] for row in sweep]
    assert shares[0] >= shares[1] >= shares[2]
