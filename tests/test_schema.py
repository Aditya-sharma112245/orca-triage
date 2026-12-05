"""Tests for strict JSON schema validation (Step 4)."""
import json
import pytest
from helpers import valid_json
from orca_ai.fake_provider import MALFORMED_TEXT
from orca_ai.schema import validate_model_output


def test_valid_output() -> None:
    """Verify valid JSON produces expected clean record and no errors."""
    raw = valid_json("High", flags=["needs_review"], case_id="X", notes="y")
    rec, errors = validate_model_output(raw)
    assert errors == []
    assert rec is not None
    assert set(rec.keys()) == {"urgency_tier", "recommended_next_steps", "flags", "confidence", "model_review"}
    assert rec["model_review"] is False


@pytest.mark.parametrize(
    "raw",
    [
        MALFORMED_TEXT,
        "[]",
        '"string"',
        "42",
        json.dumps({"recommended_next_steps": ["a"], "flags": [], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "flags": [], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": []}),
        valid_json("high"),
        valid_json("Urgent"),
        json.dumps({"urgency_tier": 3, "recommended_next_steps": ["a"], "flags": [], "confidence": 0.5}),
        valid_json("Low", steps=[]),
        valid_json("Low", steps=[""]),
        valid_json("Low", steps=["   "]),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": [5], "flags": [], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": "do x", "flags": [], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": "needs_review", "confidence": 0.5}),
        valid_json("Low", flags=["foo"]),
        valid_json("Low", flags=["served_by_fallback"]),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": [1], "confidence": 0.5}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": [], "confidence": True}),
        valid_json("Low", confidence=1.5),
        valid_json("Low", confidence=-0.1),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": [], "confidence": "0.7"}),
        json.dumps({"urgency_tier": "Low", "recommended_next_steps": ["a"], "flags": [], "confidence": None}),
    ],
)
def test_invalid_outputs_rejected(raw: str) -> None:
    """Verify all invalid schema variants are rejected with non-empty errors."""
    rec, errors = validate_model_output(raw)
    assert rec is None
    assert len(errors) >= 1


@pytest.mark.parametrize("bad_num", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_confidence_rejected(bad_num: str) -> None:
    """Verify NaN and Infinity confidence values are rejected."""
    raw = f'{{"urgency_tier":"Low","recommended_next_steps":["a"],"flags":[],"confidence":{bad_num}}}'
    rec, errors = validate_model_output(raw)
    assert rec is None
    assert "confidence must be a finite number" in errors


def test_malformed_exact_error() -> None:
    """Verify MALFORMED_TEXT returns exact 'not valid JSON' error."""
    rec, errors = validate_model_output(MALFORMED_TEXT)
    assert rec is None
    assert errors == ["not valid JSON"]


def test_multiple_errors_collected() -> None:
    """Verify validator collects all errors rather than stopping at first."""
    rec, errors = validate_model_output(valid_json("high", confidence=2))
    assert rec is None
    assert len(errors) >= 2


def test_model_review_handling_and_confidence_boundaries() -> None:
    """Verify requires_human_review handling and 0/1 confidence boundaries."""
    rec1, e1 = validate_model_output(valid_json("Low", confidence=0, review=True))
    assert e1 == [] and rec1 is not None and rec1["model_review"] is True

    rec2, e2 = validate_model_output(valid_json("Low", confidence=1))
    assert e2 == [] and rec2 is not None and rec2["model_review"] is False

    raw_bad_rev = json.dumps({
        "urgency_tier": "Low",
        "recommended_next_steps": ["a"],
        "flags": [],
        "confidence": 0.0,
        "requires_human_review": "yes",
    })
    rec3, e3 = validate_model_output(raw_bad_rev)
    assert e3 == [] and rec3 is not None and rec3["model_review"] is False


def test_bytes_rejected_and_negative_zero_normalized() -> None:
    """Verify bytes input is rejected and -0.0 confidence normalizes to +0.0."""
    import math
    rec_b, errs_b = validate_model_output(b'{"urgency_tier":"Low","recommended_next_steps":["a"],"flags":[],"confidence":0.5}')  # type: ignore[arg-type]
    assert rec_b is None and errs_b == ["not valid JSON"]

    rec_nz, errs_nz = validate_model_output('{"urgency_tier":"Low","recommended_next_steps":["a"],"flags":[],"confidence":-0.0}')
    assert errs_nz == [] and rec_nz is not None
    assert math.copysign(1.0, rec_nz["confidence"]) == 1.0
