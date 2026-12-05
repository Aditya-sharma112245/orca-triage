"""Tests for TriageClient (Step 3)."""
import pytest
from helpers import NOSLEEP, ScriptedProvider, valid_json
from orca_ai.client import TriageClient
from orca_ai.fake_provider import FakeLLMProvider, MALFORMED_TEXT
from orca_ai.pricing import cost_nano


def test_primary_succeeds_first_try() -> None:
    """Verify primary success without retries or fallback."""
    sleeps: list[float] = []
    p = ScriptedProvider("orca-primary", [valid_json("Low")])
    f = ScriptedProvider("orca-fallback", [])
    client = TriageClient(p, f, sleep=sleeps.append)
    res = client.complete("prompt", "note")
    assert res.ok is True
    assert res.provider == "orca-primary"
    assert res.used_fallback is False
    assert res.primary_failures == 0
    assert sleeps == []
    assert len(res.transport_attempts) == 1
    assert res.transport_attempts[0]["ok"] is True


def test_primary_retries_then_succeeds() -> None:
    """Verify exponential backoff sleep on transient primary failure."""
    sleeps: list[float] = []
    p = ScriptedProvider("orca-primary", ["fail", valid_json("Medium")])
    f = ScriptedProvider("orca-fallback", [])
    client = TriageClient(p, f, sleep=sleeps.append)
    res = client.complete("prompt", "note")
    assert res.ok is True
    assert res.primary_failures == 1
    assert sleeps == [0.1]
    assert len(res.transport_attempts) == 2
    assert res.transport_attempts[0]["ok"] is False
    assert res.transport_attempts[0]["error_type"] == "LLMError"


def test_primary_exhausted_fallback_succeeds() -> None:
    """Verify fallback is used after 3 primary failures with exact 2 sleeps."""
    sleeps: list[float] = []
    p = ScriptedProvider("orca-primary", ["fail", "fail", "fail"])
    f = ScriptedProvider("orca-fallback", [valid_json("High")])
    client = TriageClient(p, f, sleep=sleeps.append)
    res = client.complete("prompt", "note")
    assert res.ok is True
    assert res.used_fallback is True
    assert res.provider == "orca-fallback"
    assert sleeps == [0.1, 0.2]
    assert res.primary_failures == 3
    assert res.fallback_failures == 0
    assert len(res.transport_attempts) == 4


def test_all_providers_exhausted_fails_safe() -> None:
    """Verify ok=False and no exception raised when all attempts fail."""
    sleeps: list[float] = []
    p = ScriptedProvider("orca-primary", ["fail", "fail", "fail"])
    f = ScriptedProvider("orca-fallback", ["fail"])
    client = TriageClient(p, f, sleep=sleeps.append)
    res = client.complete("prompt", "note")
    assert res.ok is False
    assert res.text is None
    assert res.provider is None
    assert res.record is None
    assert res.error == "all providers exhausted"
    assert res.primary_failures == 3
    assert res.fallback_failures == 1


def test_max_attempts_one_no_sleep() -> None:
    """Verify max_attempts=1 goes straight to fallback with no sleeps."""
    sleeps: list[float] = []
    p = ScriptedProvider("orca-primary", ["fail"])
    f = ScriptedProvider("orca-fallback", [valid_json("Low")])
    client = TriageClient(p, f, max_attempts=1, sleep=sleeps.append)
    res = client.complete("prompt", "note")
    assert res.ok is True
    assert sleeps == []
    assert res.used_fallback is True


def test_tracker_records_failures_and_fallback_rates() -> None:
    """Verify tracker counts failed calls at 0 cost and prices fallback at fallback rates."""
    p = ScriptedProvider("orca-primary", ["fail", "fail", valid_json("Low")])
    f = ScriptedProvider("orca-fallback", [])
    client = TriageClient(p, f, sleep=NOSLEEP)
    res = client.complete("prompt", "note")
    assert len(client.tracker.records) == 3
    assert client.tracker.records[0].ok is False
    assert client.tracker.records[0].cost_nano == 0
    assert client.tracker.records[1].ok is False
    assert res.cost_nano == cost_nano("orca-primary", res.input_tokens, res.output_tokens)

    p2 = ScriptedProvider("orca-primary", ["fail", "fail", "fail"])
    f2 = ScriptedProvider("orca-fallback", [valid_json("Low")])
    client2 = TriageClient(p2, f2, sleep=NOSLEEP)
    res2 = client2.complete("prompt", "note")
    assert res2.cost_nano == cost_nano("orca-fallback", res2.input_tokens, res2.output_tokens)


def test_feature_and_session_attribution() -> None:
    """Verify feature and session totals are tracked separately."""
    p = ScriptedProvider("orca-primary", [valid_json("Low"), valid_json("Low")])
    f = ScriptedProvider("orca-fallback", [])
    client = TriageClient(p, f, sleep=NOSLEEP)
    client.complete("prompt", "note", feature="triage", session="s1")
    client.complete("prompt", "note", feature="other", session="s2")
    assert set(client.tracker.totals("feature").keys()) == {"triage", "other"}
    assert set(client.tracker.totals("session").keys()) == {"s1", "s2"}


def test_malformed_text_is_transport_ok() -> None:
    """Verify client does not validate JSON and returns malformed text as ok=True."""
    p = ScriptedProvider("orca-primary", [MALFORMED_TEXT])
    f = ScriptedProvider("orca-fallback", [])
    client = TriageClient(p, f, sleep=NOSLEEP)
    res = client.complete("prompt", "note")
    assert res.ok is True
    assert res.text == MALFORMED_TEXT


def test_invalid_max_attempts_raises() -> None:
    """Verify ValueError when max_attempts < 1."""
    p = ScriptedProvider("orca-primary", [])
    f = ScriptedProvider("orca-fallback", [])
    with pytest.raises(ValueError):
        TriageClient(p, f, max_attempts=0)


def test_non_llm_error_propagates() -> None:
    """Verify unexpected exceptions are not caught as LLMError."""
    class BuggyProvider:
        name = "orca-primary"
        def complete(self, prompt, note):
            raise ValueError("boom")

    client = TriageClient(BuggyProvider(), ScriptedProvider("orca-fallback", []), sleep=NOSLEEP)
    with pytest.raises(ValueError, match="boom"):
        client.complete("prompt", "note")


def test_statistical_fallback_exercise() -> None:
    """Verify real fake providers exercise fallback in ~15% of calls when max_attempts=1."""
    p = FakeLLMProvider("orca-primary", 0.15, 0.05, seed=1, sleep=NOSLEEP)
    f = FakeLLMProvider("orca-fallback", 0.02, 0.25, seed=100001, sleep=NOSLEEP)
    client = TriageClient(p, f, max_attempts=1, sleep=NOSLEEP)
    used_fb = sum(1 for _ in range(3000) if client.complete("prompt", "note").used_fallback)
    share = used_fb / 3000
    assert 0.12 <= share <= 0.18
