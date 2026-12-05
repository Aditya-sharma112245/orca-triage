"""Tests for the deterministic FakeLLMProvider (Step 1)."""
import json
import pytest
from orca_ai.fake_provider import FakeLLMProvider, LLMError, MALFORMED_TEXT

NOSLEEP = lambda s: None


@pytest.mark.parametrize(
    ("note", "expected_tier"),
    [
        ("there is a weapon", "Critical"),
        ("a plan to harm", "Critical"),
        ("in immediate danger", "Critical"),
        ("unsafe home", "High"),
        ("child missing", "High"),
        ("left unsupervised", "High"),
        ("a follow-up call", "Low"),
        ("weekly check-in", "Low"),
        ("documentation update only", "Low"),
        ("client feels sad", "Medium"),
        ("weapon and follow-up", "Critical"),
        ("unsafe and check-in", "High"),
        ("WEAPON", "Critical"),
    ],
)
def test_rule_table(note: str, expected_tier: str) -> None:
    """Verify keyword tier rules, precedence, and case-insensitivity."""
    provider = FakeLLMProvider("p", failure_rate=0.0, malformed_rate=0.0, sleep=NOSLEEP)
    resp = provider.complete("prompt", note)
    data = json.loads(resp.text)
    assert data["urgency_tier"] == expected_tier


@pytest.mark.parametrize(
    ("note", "expected_flags"),
    [
        ("weapon", ["needs_review"]),
        ("unsafe", ["needs_review"]),
        ("follow-up", []),
        ("sad", []),
    ],
)
def test_flags_and_confidence(note: str, expected_flags: list[str]) -> None:
    """Verify flags for High/Critical vs Low/Medium and fixed confidence 0.7."""
    provider = FakeLLMProvider("p", failure_rate=0.0, malformed_rate=0.0, sleep=NOSLEEP)
    data = json.loads(provider.complete("prompt", note).text)
    assert data["flags"] == expected_flags
    assert data["confidence"] == 0.7


def test_tokens() -> None:
    """Verify input_tokens minimum 20 and valid output_tokens == 18."""
    provider = FakeLLMProvider("p", failure_rate=0.0, malformed_rate=0.0, sleep=NOSLEEP)
    r_short = provider.complete("one two three four five", "sad")
    assert r_short.input_tokens == 20
    assert r_short.output_tokens == 18

    r_long = provider.complete("w " * 50, "sad")
    assert r_long.input_tokens == 50
    assert r_long.output_tokens == 18


def test_malformed() -> None:
    """Verify malformed output contract and token count."""
    provider = FakeLLMProvider("p", failure_rate=0.0, malformed_rate=1.0, sleep=NOSLEEP)
    resp = provider.complete("prompt", "sad")
    assert resp.text == MALFORMED_TEXT
    assert resp.output_tokens == 10
    with pytest.raises(json.JSONDecodeError):
        json.loads(resp.text)


def test_failure() -> None:
    """Verify transient LLMError message format."""
    provider = FakeLLMProvider("p", failure_rate=1.0, malformed_rate=0.0, sleep=NOSLEEP)
    with pytest.raises(LLMError, match=r"^p: simulated transient failure$"):
        provider.complete("prompt", "sad")


def _outcomes(provider: FakeLLMProvider, n: int) -> list[str]:
    """Collect n outcomes ('fail', 'malformed', or tier) from provider."""
    out = []
    for _ in range(n):
        try:
            resp = provider.complete("prompt", "sad")
        except LLMError:
            out.append("fail")
            continue
        try:
            out.append(json.loads(resp.text)["urgency_tier"])
        except json.JSONDecodeError:
            out.append("malformed")
    return out


def test_determinism() -> None:
    """Verify same seed produces identical sequences and different seeds differ."""
    p1 = FakeLLMProvider("p", failure_rate=0.15, malformed_rate=0.05, seed=7, sleep=NOSLEEP)
    p2 = FakeLLMProvider("p", failure_rate=0.15, malformed_rate=0.05, seed=7, sleep=NOSLEEP)
    p3 = FakeLLMProvider("p", failure_rate=0.15, malformed_rate=0.05, seed=8, sleep=NOSLEEP)
    o1 = _outcomes(p1, 200)
    o2 = _outcomes(p2, 200)
    o3 = _outcomes(p3, 200)
    assert o1 == o2
    assert o1 != o3


@pytest.mark.parametrize(
    ("name", "fail_r", "mal_r", "seed", "fail_tol", "mal_tol"),
    [
        ("orca-primary", 0.15, 0.05, 1, 0.01, 0.01),
        ("orca-fallback", 0.02, 0.25, 100001, 0.01, 0.02),
    ],
)
def test_observed_rates(
    name: str, fail_r: float, mal_r: float, seed: int, fail_tol: float, mal_tol: float
) -> None:
    """Verify empirical failure and malformed rates over 10,000 calls."""
    provider = FakeLLMProvider(name, failure_rate=fail_r, malformed_rate=mal_r, seed=seed, sleep=NOSLEEP)
    out = _outcomes(provider, 10_000)
    fails = sum(1 for x in out if x == "fail")
    non_fails = 10_000 - fails
    malformed = sum(1 for x in out if x == "malformed")
    assert abs((fails / 10_000) - fail_r) <= fail_tol
    assert abs((malformed / non_fails) - mal_r) <= mal_tol


def test_latency_requested() -> None:
    """Verify sleep(0.020) is called once per complete()."""
    calls: list[float] = []
    provider = FakeLLMProvider("p", failure_rate=0.0, malformed_rate=0.0, sleep=calls.append)
    for _ in range(3):
        provider.complete("prompt", "sad")
    assert calls == [0.02, 0.02, 0.02]
