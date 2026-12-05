"""Tests for AuditLogger and audit record schema (Step 7 & 8)."""
import json
from helpers import FIXED_NOW, FIXED_TS, NOSLEEP, ScriptedProvider, valid_json
from orca_ai.audit import AuditLogger
from orca_ai.client import TriageClient
from orca_ai.fake_provider import MALFORMED_TEXT
from orca_ai.pipeline import TriagePipeline

NOTE = "Client reported their partner has access to a weapon and recent threats were made."
EXPECTED_KEYS = {
    "ts",
    "case_id",
    "prompt_version",
    "attempts",
    "transport_attempts",
    "transport_failures",
    "fallback_calls",
    "responses",
    "raw_model_output",
    "validated_output",
    "final_output",
    "retry_happened",
    "guardrail_intervened",
    "guardrail_removed",
    "review_reasons",
    "served_by",
    "used_fallback",
    "failsafe",
    "failsafe_reason",
    "input_tokens",
    "output_tokens",
    "cost_nano",
    "wasted_cost_nano",
}


def test_audit_fields_timestamp_and_no_note_text(tmp_path) -> None:
    """Verify all audit fields exist, ts matches fixed clock, and note text is absent."""
    audit_path = tmp_path / "audit.jsonl"
    p = ScriptedProvider("orca-primary", [valid_json("Critical")])
    f = ScriptedProvider("orca-fallback", [])
    pipe = TriagePipeline(TriageClient(p, f, sleep=NOSLEEP), audit=AuditLogger(audit_path, clock=FIXED_NOW))
    pipe.triage("C06", NOTE)

    file_text = audit_path.read_text(encoding="utf-8")
    lines = file_text.splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert set(entry.keys()) == EXPECTED_KEYS
    assert entry["ts"] == FIXED_TS.isoformat()
    assert NOTE not in file_text
    assert "access to a weapon" not in file_text


def test_audit_failsafe_and_append_and_token_sums(tmp_path) -> None:
    """Verify fail-safe writes a line, multiple calls append, and totals equal attempt sums."""
    audit_path = tmp_path / "audit.jsonl"
    p = ScriptedProvider("orca-primary", [MALFORMED_TEXT, valid_json("Low"), "fail", "fail", "fail"])
    f = ScriptedProvider("orca-fallback", ["fail"])
    pipe = TriagePipeline(TriageClient(p, f, sleep=NOSLEEP), audit=AuditLogger(audit_path, clock=FIXED_NOW))

    pipe.triage("C01", "Routine follow-up call completed.")
    pipe.triage("C02", "Another note")

    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2

    e1, e2 = entries
    assert e1["input_tokens"] == sum(a["input_tokens"] for a in e1["attempts"])
    assert e1["output_tokens"] == sum(a["output_tokens"] for a in e1["attempts"])
    assert e1["cost_nano"] == sum(a["cost_nano"] for a in e1["attempts"])

    assert e2["failsafe"] is True
    assert e2["served_by"] is None
    assert e2["validated_output"] is None
