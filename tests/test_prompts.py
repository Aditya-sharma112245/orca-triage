"""Tests for prompts and preprocessing (Step 6)."""
import json
import pytest
from helpers import NOSLEEP
from orca_ai.fake_provider import FakeLLMProvider
from orca_ai.prompts import (
    build_corrective_prompt,
    build_prompt,
    preprocess_v1,
    preprocess_v2,
)
from triage_eval.dataset import CASES


def test_prompt_embedding_and_structure() -> None:
    """Verify note embedding, placeholder removal, and v2 length/example markers."""
    note = CASES[0]["note"]
    p1, n1 = build_prompt("v1", note)
    p2, n2 = build_prompt("v2", note)

    for p, n in ((p1, n1), (p2, n2)):
        assert n in p
        assert "<<NOTE>>" not in p
        assert "<case_note>" in p

    assert len(p2.split()) - len(p1.split()) >= 80
    assert "worked example" in p2
    assert "worked example" not in p1


def test_preprocessing_rules() -> None:
    """Verify v1 identity and exact v2 preprocessing outputs."""
    by_id = {c["id"]: c["note"] for c in CASES}
    for c in CASES:
        assert preprocess_v1(c["note"]) == c["note"]

    assert "missing" in preprocess_v2(by_id["C02"])
    assert "follow-up" not in preprocess_v2(by_id["C08"])
    assert preprocess_v2(by_id["C01"]) == "Routine follow-up call completed. Client doing well."
    assert preprocess_v2(by_id["C05"]) == by_id["C05"]
    assert preprocess_v2(by_id["C04"]) == "New intake. Client requesting general information about available services."
    assert "no immediate danger" in preprocess_v2("in no immediate danger")


def test_braces_in_note_do_not_crash() -> None:
    """Verify JSON braces in a case note are handled safely."""
    note = 'client wrote {"a": 1}'
    for v in ("v1", "v2"):
        prompt, _ = build_prompt(v, note)
        assert note in prompt


def test_corrective_prompt_format_and_truncation() -> None:
    """Verify corrective prompt includes original prompt, errors, and 200-char truncation."""
    cp = build_corrective_prompt("ORIG", "x" * 500, ["e1", "e2"])
    assert "ORIG" in cp
    assert "e1; e2" in cp
    assert ("x" * 200) in cp
    assert ("x" * 201) not in cp


def test_unknown_version_raises() -> None:
    """Verify ValueError on unknown prompt version."""
    with pytest.raises(ValueError):
        build_prompt("v3", "n")


def test_real_fake_no_noise_tiers() -> None:
    """Verify deterministic tiers on the 10 dataset notes for v1 and v2."""
    expected = {
        "v1": ["Low", "Low", "Critical", "Medium", "High", "Critical", "Low", "Low", "High", "Medium"],
        "v2": ["Low", "High", "Critical", "Medium", "High", "Critical", "Low", "Medium", "High", "Medium"],
    }
    for version, exp_tiers in expected.items():
        provider = FakeLLMProvider("p", 0.0, 0.0, sleep=NOSLEEP)
        tiers = [
            json.loads(provider.complete(*build_prompt(version, c["note"])).text)["urgency_tier"]
            for c in CASES
        ]
        assert tiers == exp_tiers
