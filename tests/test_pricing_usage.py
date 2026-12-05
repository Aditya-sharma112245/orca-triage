"""Tests for pricing and usage tracking (Step 2)."""
import pytest
from orca_ai.pricing import cost_nano, nano_to_usd
from orca_ai.usage import UsageTracker


def test_cost_nano_values() -> None:
    """Verify exact integer nano-dollar math for primary and fallback."""
    assert cost_nano("orca-primary", 120, 18) == 630_000
    assert cost_nano("orca-fallback", 120, 18) == 87_000
    assert cost_nano("orca-primary", 1_000_000, 0) == 3_000_000_000
    assert nano_to_usd(3_000_000_000) == 3.0


def test_unknown_provider_raises() -> None:
    """Verify KeyError on unknown provider."""
    with pytest.raises(KeyError):
        cost_nano("gpt-x", 1, 1)


def test_tracker_adds_up() -> None:
    """Verify per-feature, per-provider, per-session, and grand_total match."""
    tracker = UsageTracker()
    c1 = cost_nano("orca-primary", 100, 18)
    c2 = cost_nano("orca-fallback", 100, 18)
    c3 = cost_nano("orca-primary", 50, 10)
    tracker.add(feature="triage", session="s1", provider="orca-primary", input_tokens=100, output_tokens=18, cost_nano=c1, ok=True)
    tracker.add(feature="triage", session="s1", provider="orca-fallback", input_tokens=100, output_tokens=18, cost_nano=c2, ok=True)
    tracker.add(feature="other", session="s2", provider="orca-primary", input_tokens=50, output_tokens=10, cost_nano=c3, ok=True)

    grand = tracker.grand_total()["cost_nano"]
    assert grand == c1 + c2 + c3
    assert sum(v["cost_nano"] for v in tracker.totals("feature").values()) == grand
    assert sum(v["cost_nano"] for v in tracker.totals("provider").values()) == grand
    assert sum(v["cost_nano"] for v in tracker.totals("session").values()) == grand


def test_failed_and_wasted_records() -> None:
    """Verify failed calls add 0 tokens/cost and wasted flag updates on demand."""
    tracker = UsageTracker()
    tracker.add(feature="triage", session="s1", provider="orca-primary", input_tokens=0, output_tokens=0, cost_nano=0, ok=False)
    c = cost_nano("orca-primary", 120, 18)
    rec = tracker.add(feature="triage", session="s1", provider="orca-primary", input_tokens=120, output_tokens=18, cost_nano=c, ok=True)

    gt1 = tracker.grand_total()
    assert gt1["calls"] == 2
    assert gt1["failed_calls"] == 1
    assert gt1["cost_nano"] == c
    assert gt1["wasted_cost_nano"] == 0

    rec.wasted = True
    gt2 = tracker.grand_total()
    assert gt2["wasted_cost_nano"] == c
    assert tracker.totals("feature")["triage"]["wasted_cost_nano"] == c


def test_invalid_group_by_raises() -> None:
    """Verify ValueError on invalid totals(by=...) argument."""
    tracker = UsageTracker()
    with pytest.raises(ValueError):
        tracker.totals("bogus")
