"""Tests for disallowed clinical-language guardrail (Step 5)."""
import copy
import pytest
from orca_ai.guardrail import FALLBACK_STEP, apply_guardrail, find_violations


def _rec(steps: list[str], tier: str = "Medium", flags: list[str] | None = None) -> dict:
    """Build a validated record fixture for guardrail tests."""
    return {
        "urgency_tier": tier,
        "recommended_next_steps": steps,
        "flags": list(flags) if flags is not None else [],
        "confidence": 0.7,
    }


@pytest.mark.parametrize(
    "bad_step",
    [
        "Consider a diagnosis of depression",
        "DIAGNOSE the client",
        "Diagnosed with X",
        "Run a diagnostic interview",
        "prescribe medication",
        "Prescription review",
        "Psychiatric disorder suspected",
        "rule out psychiatric  disorders",
        "Check medication dosage",
        "Medication dosages need review",
    ],
)
def test_disallowed_steps_dropped(bad_step: str) -> None:
    """Verify every clinical/diagnostic pattern is detected and dropped."""
    new, intervened, removed = apply_guardrail(_rec([bad_step]))
    assert intervened is True
    assert removed == [bad_step]
    assert new["recommended_next_steps"] == [FALLBACK_STEP]
    assert "clinical_language_removed" in new["flags"]
    assert new["requires_human_review"] is True


def test_clean_step_kept() -> None:
    """Verify clean steps pass through without intervention."""
    inp = _rec(["Schedule caseworker contact within 24 hours"])
    new, intervened, removed = apply_guardrail(inp)
    assert intervened is False
    assert removed == []
    assert new["recommended_next_steps"] == ["Schedule caseworker contact within 24 hours"]
    assert new["flags"] == []
    assert "requires_human_review" not in new


def test_mixed_steps_keeps_clean_ones() -> None:
    """Verify only offending steps are removed from a mixed list."""
    inp = _rec(["Call client", "diagnose anxiety", "Visit home"])
    new, intervened, removed = apply_guardrail(inp)
    assert intervened is True
    assert new["recommended_next_steps"] == ["Call client", "Visit home"]
    assert removed == ["diagnose anxiety"]


def test_flag_not_duplicated() -> None:
    """Verify clinical_language_removed is added once even if already present."""
    inp = _rec(["diagnose anxiety"], flags=["clinical_language_removed"])
    new, intervened, _ = apply_guardrail(inp)
    assert intervened is True
    assert new["flags"].count("clinical_language_removed") == 1


def test_known_word_boundary_gap() -> None:
    """Document known gap: 'undiagnosed' does not match \\bdiagnos\\w*."""
    assert find_violations("undiagnosed condition") == []


def test_input_not_mutated_and_low_tier_forces_review() -> None:
    """Verify input dict is untouched and Low tier still forces review on intervention."""
    inp = _rec(["prescribe rest"], tier="Low")
    snapshot = copy.deepcopy(inp)
    new, intervened, _ = apply_guardrail(inp)
    assert inp == snapshot
    assert intervened is True
    assert new["urgency_tier"] == "Low"
    assert new["requires_human_review"] is True
