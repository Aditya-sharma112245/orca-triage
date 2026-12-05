"""Case triage pipeline: prompt, client call, schema retry, guardrails, override, and audit."""
import copy

from orca_ai.audit import AuditLogger
from orca_ai.client import TriageClient
from orca_ai.guardrail import FALLBACK_STEP, apply_guardrail
from orca_ai.prompts import PROMPT_VERSIONS, build_corrective_prompt, build_prompt
from orca_ai.schema import ALLOWED_FLAGS, TIERS, validate_model_output

FINAL_KEYS = (
    "case_id",
    "urgency_tier",
    "recommended_next_steps",
    "flags",
    "confidence",
    "requires_human_review",
)


def _dedupe(items: list[str]) -> list[str]:
    """Return items deduplicated while preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_final(case_id: str, rec: dict, review: bool) -> dict:
    """Assemble the final record in FINAL_KEYS order, enforcing the review/flag invariant."""
    flags = _dedupe(rec["flags"])
    if review and "needs_review" not in flags:
        flags.append("needs_review")
    return {
        "case_id": case_id,
        "urgency_tier": rec["urgency_tier"],
        "recommended_next_steps": list(rec["recommended_next_steps"]),
        "flags": flags,
        "confidence": rec["confidence"],
        "requires_human_review": bool(review),
    }


def failsafe_record(case_id: str) -> dict:
    """Return the D5 fail-safe record (High, review, triage_failed)."""
    return {
        "case_id": case_id,
        "urgency_tier": "High",
        "recommended_next_steps": [FALLBACK_STEP],
        "flags": ["triage_failed", "needs_review"],
        "confidence": 0.0,
        "requires_human_review": True,
    }


def enforce_critical_override(final: dict, reasons: list[str]) -> dict:
    """If tier is Critical, force review (and needs_review flag). Always the last rule."""
    if final["urgency_tier"] == "Critical" and not final["requires_human_review"]:
        final["requires_human_review"] = True
        reasons.append("critical")
    if final["requires_human_review"] and "needs_review" not in final["flags"]:
        final["flags"].append("needs_review")
    return final


def check_invariants(final: dict) -> None:
    """Assert the safety invariants of a final record."""
    assert tuple(final) == FINAL_KEYS
    assert final["urgency_tier"] in TIERS
    assert set(final["flags"]) <= ALLOWED_FLAGS
    assert isinstance(final["requires_human_review"], bool)
    assert not (final["urgency_tier"] == "Critical" and not final["requires_human_review"])
    assert final["requires_human_review"] == ("needs_review" in final["flags"])
    assert final["recommended_next_steps"]


class TriagePipeline:
    """Orchestrates structured case triage with schema retry, guardrails, and audit logging."""

    def __init__(
        self,
        client: TriageClient,
        prompt_version: str = "v1",
        audit: AuditLogger | None = None,
        max_responses: int = 3,
        session: str = "default",
        catch_unexpected: bool = False,
    ) -> None:
        """Initialize the pipeline and validate configuration."""
        if prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f"unknown prompt version: {prompt_version}")
        if max_responses < 1:
            raise ValueError("max_responses must be >= 1")
        self.client = client
        self.prompt_version = prompt_version
        self.audit = audit
        self.max_responses = max_responses
        self.session = session
        self.catch_unexpected = catch_unexpected
        self.last_trace: dict | None = None

    def _build_trace(
        self,
        case_id: str,
        state: dict,
        validated_output: dict | None,
        final_output: dict,
        guardrail_intervened: bool,
        guardrail_removed: list[str],
        review_reasons: list[str],
        served_by: str | None,
        failsafe: bool,
        failsafe_reason: str | None,
    ) -> dict:
        """Build the audit trace dictionary from accumulated pipeline state."""
        attempts = state["attempts"]
        return {
            "case_id": case_id,
            "prompt_version": self.prompt_version,
            "attempts": attempts,
            "transport_attempts": state["transport_attempts"],
            "transport_failures": state["transport_failures"],
            "fallback_calls": state["fallback_calls"],
            "responses": state["responses"],
            "raw_model_output": state["last_raw"],
            "validated_output": validated_output,
            "final_output": final_output,
            "retry_happened": state["responses"] > 1,
            "guardrail_intervened": guardrail_intervened,
            "guardrail_removed": guardrail_removed,
            "review_reasons": review_reasons,
            "served_by": served_by,
            "used_fallback": state["used_fallback"],
            "failsafe": failsafe,
            "failsafe_reason": failsafe_reason,
            "input_tokens": sum(a["input_tokens"] for a in attempts),
            "output_tokens": sum(a["output_tokens"] for a in attempts),
            "cost_nano": sum(a["cost_nano"] for a in attempts),
            "wasted_cost_nano": sum(a["cost_nano"] for a in attempts if not a["valid"]),
        }

    def _run(self, case_id: str, note: str, state: dict) -> tuple[dict, dict]:
        """Execute triage flow, mutating state incrementally so partial usage is preserved."""
        original_prompt, processed = build_prompt(self.prompt_version, note)
        prompt = original_prompt
        accepted: dict | None = None
        served_by: str | None = None
        accepted_via_fallback = False
        failsafe_reason: str | None = None

        while state["responses"] < self.max_responses:
            rec_start = len(self.client.tracker.records)
            try:
                res = self.client.complete(prompt, processed, feature="triage", session=self.session)
            except Exception:
                provider_attempts: dict[str, int] = {}
                for rec in self.client.tracker.records[rec_start:]:
                    provider_attempts[rec.provider] = provider_attempts.get(rec.provider, 0) + 1
                    state["transport_attempts"].append(
                        {
                            "provider": rec.provider,
                            "attempt": provider_attempts[rec.provider],
                            "ok": rec.ok,
                            "error_type": None if rec.ok else "LLMError",
                            "input_tokens": rec.input_tokens,
                            "output_tokens": rec.output_tokens,
                            "cost_nano": rec.cost_nano,
                        }
                    )
                    if not rec.ok:
                        state["transport_failures"] += 1
                    if rec.provider == self.client.fallback.name:
                        state["fallback_calls"] += 1
                        state["used_fallback"] = True
                raise
            state["transport_attempts"].extend(res.transport_attempts)
            state["transport_failures"] += res.primary_failures + res.fallback_failures
            state["fallback_calls"] += res.fallback_failures + (
                1 if res.used_fallback and res.ok else 0
            )
            if res.used_fallback:
                state["used_fallback"] = True
            if not res.ok:
                failsafe_reason = "providers exhausted"
                break

            raw_text = res.text if isinstance(res.text, str) else ("" if res.text is None else str(res.text))
            state["responses"] += 1
            state["last_raw"] = raw_text
            record, errors = validate_model_output(raw_text)
            state["attempts"].append(
                {
                    "provider": res.provider,
                    "raw_output": raw_text,
                    "valid": not errors,
                    "errors": errors,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "cost_nano": res.cost_nano,
                }
            )
            if not errors:
                accepted = record
                served_by = res.provider
                accepted_via_fallback = res.used_fallback
                break

            if res.record is not None:
                res.record.wasted = True
            prompt = build_corrective_prompt(original_prompt, raw_text, errors)

        if accepted is None and failsafe_reason is None:
            failsafe_reason = f"schema invalid after {state['responses']} responses"

        if accepted is not None:
            validated_output = copy.deepcopy(accepted)
            rec, intervened, removed = apply_guardrail(accepted)
            reasons: list[str] = []
            if accepted["model_review"] or "needs_review" in accepted["flags"]:
                reasons.append("model_flag")
            if intervened:
                reasons.append("guardrail")
            if accepted_via_fallback:
                if "served_by_fallback" not in rec["flags"]:
                    rec["flags"].append("served_by_fallback")
                reasons.append("fallback")
            if rec["confidence"] < 0.5:
                reasons.append("low_confidence")
            review = bool(reasons)
            final = build_final(case_id, rec, review)
            final = enforce_critical_override(final, reasons)
            trace = self._build_trace(
                case_id=case_id,
                state=state,
                validated_output=validated_output,
                final_output=final,
                guardrail_intervened=intervened,
                guardrail_removed=removed,
                review_reasons=reasons,
                served_by=served_by,
                failsafe=False,
                failsafe_reason=None,
            )
            return final, trace

        final = enforce_critical_override(failsafe_record(case_id), [])
        trace = self._build_trace(
            case_id=case_id,
            state=state,
            validated_output=None,
            final_output=final,
            guardrail_intervened=False,
            guardrail_removed=[],
            review_reasons=[],
            served_by=None,
            failsafe=True,
            failsafe_reason=failsafe_reason,
        )
        return final, trace

    def triage(self, case_id: str, note: str) -> dict:
        """Triage a case note and return the validated, guardrailed final record."""
        state = {
            "responses": 0,
            "attempts": [],
            "transport_attempts": [],
            "transport_failures": 0,
            "fallback_calls": 0,
            "used_fallback": False,
            "last_raw": None,
        }
        try:
            final, trace = self._run(case_id, note, state)
        except Exception as exc:
            if not self.catch_unexpected:
                raise
            final = enforce_critical_override(failsafe_record(case_id), [])
            trace = self._build_trace(
                case_id=case_id,
                state=state,
                validated_output=None,
                final_output=final,
                guardrail_intervened=False,
                guardrail_removed=[],
                review_reasons=[],
                served_by=None,
                failsafe=True,
                failsafe_reason=f"internal error: {type(exc).__name__}",
            )

        check_invariants(final)
        self.last_trace = trace
        if self.audit is not None:
            self.audit.write(trace)
        return final
