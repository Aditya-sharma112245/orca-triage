# ORCA AI Layer — Design Decisions Brief

## 1. Guardrail Enforcement Strategy

**Conflict:** Caseworker safety vs. triage continuity and latency.

In [guardrail.py](orca_ai/guardrail.py), I chose **strip offending steps and force review**: each item in `recommended_next_steps` matching `DISALLOWED_PATTERNS` (`diagnos*`, `prescri*`, `psychiatric disorder*`, `medication dosage*`) is dropped, `"clinical_language_removed"` is added to `flags`, `requires_human_review` is set to `True`, and if every step is dropped we substitute `["Manual triage required"]`. The pre-guardrail `validated_output` and `guardrail_removed` list are preserved in [audit.py](orca_ai/audit.py).

| Option | Effect on Caseworker & System | Verdict |
|---|---|---|
| Pass through flagged | Leaves diagnostic/prescriptive text visible in UI | Rejected (unsafe under field time pressure) |
| Reject and retry | Pays extra round-trip (`~$0.0006`–`$0.0012`) and risks burning the 3-response cap into a `High` fail-safe | Rejected (discards valid tier + clean steps) |
| **Drop offending steps + force review** | **Removes unsafe text while keeping valid urgency & clean actions** | **Chosen** |

**Does this differ between `Critical` and `Low`?** The code applies one uniform mechanism, though the operational rationale differs by tier:
- On **`Critical`**, `enforce_critical_override` already guarantees `requires_human_review=True`. Rejecting and retrying would add latency and risk exhausting the 3-response validation cap, degrading a `Critical` alert into a `High` fail-safe (`"Manual triage required"`). Stripping unsafe steps preserves the `Critical` escalation and any clean safety actions immediately.
- On **`Low`**, forcing `requires_human_review=True` on intervention is the primary safety net: clinical wording in a `Low`-tier output signals the model may have misread symptom severity, so escalation catches potential under-triage at minimal reviewer cost.

**Known trade-off:** Using a stand-in regex taxonomy (`\bdiagnos\w*`) misses prefixed forms like `"undiagnosed"` or `"misdiagnosed"` (documented as `D20`), and dropping a step assumes the human reviewer will replace any removed context.

---

## 2. Fallback Provider Trust

**Conflict:** Availability (`orca-fallback` `failure_rate=0.02` vs `0.15` on primary) vs. semantic reliability (`malformed_rate=0.25` vs `0.05`).

**A fallback-served result should NOT be treated identically downstream.** Schema validation ([schema.py](orca_ai/schema.py)) already catches the 25% malformed outputs; the real operational risk is the remaining 75%—schema-valid JSON from a weaker, 6–10× cheaper model (`$0.50/$1.50` vs `$3.00/$15.00` per 1M tokens) whose `urgency_tier` or steps may still be clinically wrong.

In [pipeline.py](orca_ai/pipeline.py), we distinguish **fallback touched** from **fallback served**:
1. **Audit trail:** Both `used_fallback` (true if fallback was invoked on any attempt) and `served_by` (provider of the accepted response) are logged alongside `fallback_calls` and `transport_attempts`. If fallback returns `MALFORMED_TEXT` on response 1 and primary serves response 2 (`test_fallback_used_but_primary_served_accepted`), `used_fallback=True` for cost accounting while `served_by="orca-primary"` so downstream does not penalize a primary-verified result.
2. **Mandatory human review:** Only when `accepted_via_fallback` is true do we append `"served_by_fallback"` to `flags`, record `"fallback"` in `review_reasons`, and force `requires_human_review=True` (before the final `Critical` override).

**Cost of this policy:** With `max_attempts=3`, primary failure exhaustion is rare (`0.15³ ≈ 0.34%`): across our 1,000-case eval, fallback was called twice (`$0.000870` counterfactual savings on `v1`, `$0.001808` on `v2`) and served `0` cases (`0.0%`). Even in our reliability sweep at `max_attempts=1`, where fallback served `143 / 1,000` cases (`14.3%`), routing fallback-only answers to human review protects against silent mis-triage without paying primary retry latency.

---

## 3. Eval Metric Choice Under Asymmetric Risk

**Conflict:** Measuring overall routing accuracy without hiding rare, high-harm misses.

Plain `agreement` treats over-triage (`Low → Critical`, wasted caseworker time) identically to under-triage (`Critical → Low`, unaddressed safety risk). In our 1,000-case eval, `v1` vs `v2` differs by 20 percentage points in `agreement` (`50.0%` vs `70.0%`), but by **6×** in mean asymmetric loss (`1.800` vs `0.300`) because `v1` under-triaged `200` cases (`C02`, `C08`) while `v2` under-triaged `0`.

In [metrics.py](triage_eval/metrics.py), I computed four complementary signals alongside the 4×4 confusion matrix:
1. **`Critical` false-negative rate — strict and lenient:** Strict counts any gold-`Critical` prediction below `Critical` (treating a `High` fail-safe as a miss); lenient excludes `failsafe=True` cases because a fail-safe explicitly escalates (`requires_human_review=True`, `["Manual triage required"]`) rather than silently misclassifying. Both are reported as raw counts plus rates (`0 / 200`) because Appendix A has only 2 distinct `Critical` notes (`C03`, `C06`), meaning a single-note flip moves rates in 50% steps.
2. **`High+` recall:** Fraction of `{High, Critical}` gold cases predicted as `{High, Critical}` (`75.0%` `300/400` on `v1` vs `100.0%` `400/400` on `v2`), surfacing `High`-tier drops like `C02` (`v1` predicted `Low`).
3. **Weighted asymmetric loss (`loss(gold, pred)`):** Over-triage costs `1 × gap`; under-triage costs `5 × gap`, multiplied by `4×` when `gold == "Critical"` (`Critical → Low` = `60` vs `Low → Critical` = `3`). These weights are explicit assumptions (`D13`) meant to rank failure severity rather than represent literal dollar costs.

---

## 4. Regression Gate

**Call: NO-GO — block `v2` from deployment.** A +4% gain in overall tier agreement (e.g., shifting 40 non-Critical notes across 1,000 cases) reduces routine misrouting and caseworker triage noise, which is genuinely valuable when alert fatigue already erodes trust in AI flags. However, doubling the `Critical` false-negative rate trades fewer routine escalations for more missed life-safety cases (`weapon`, `plan to harm`), where the downside is irreversible harm rather than wasted staff minutes. In [compare.py](triage_eval/compare.py), `gate()` blocks any candidate where `critical_fn_strict_count` or `critical_fn_lenient_count` increases or `high_plus_recall` drops—using raw counts rather than ratios because doubling a `0` baseline is undefined and 2 `Critical` notes create coarse rate jumps—and `test_stub_gate_demo_blocks_more_accurate_but_unsafe_v2` verifies it by rejecting a `v2` stub that raises accuracy from `80%` to `90%` while missing `C06`. Even if the extra misses were `High` fail-safes rather than silent `Low` errors, I would hold `v2` in shadow/offline debugging until we fix the regression on `Critical` sensitivity.

---

## 5. Cost vs. Safety Trade-Off

**Conflict:** Token/latency spend on retries vs. falling back to manual triage prematurely.

**Concrete stopping rule (`D4`):** Cap each case at **3 billable model responses** (1 initial + up to 2 corrective re-prompts built from the original prompt plus only the latest validation errors, `D19`). Transient `LLMError` failures use a separate client transport budget (`max_attempts=3` primary with `0.1s`/`0.2s` backoff + `fallback_attempts=1`, worst case `3 × 4 = 12` provider calls) and cost 0 tokens, so network/429 errors never consume validation retries.

With primary `malformed_rate=0.05`, `~5.0%` of cases trigger a 2nd response (`51 / 1,000` in our eval; wasted cost is `3.9%` on `v1` and `4.4%` on `v2` at `$0.000607` and `$0.001198` mean cost/case), `~0.25%` (`0.05²`) need a 3rd response, and only `~0.0125%` (`0.05³`) fail all 3 (`0 / 1,000` fail-safes observed). A 4th response would only recover `~0.0125%` of primary traffic while repeatedly paying tokens on a prompt/output pair that failed 3 times. Our reliability sweep also shows why transport retries matter: dropping primary `max_attempts` from `3` to `1` cuts mean cost ~12% (`$0.000607 → $0.000533`), but increases fail-safes from `0` to `3` as `14.3%` of cases hit fallback's `25%` malformed rate (`0.25³ ≈ 1.56%`).

**What "failing safe" returns (`D5`):** Never `"Low"`. After 3 invalid responses, provider exhaustion, or an internal error under `catch_unexpected=True`, the pipeline returns:
```json
{
  "case_id": "<from input>",
  "urgency_tier": "High",
  "recommended_next_steps": ["Manual triage required"],
  "flags": ["triage_failed", "needs_review"],
  "confidence": 0.0,
  "requires_human_review": true
}
```
All prior billable usage, wasted cost, and `transport_attempts` are preserved in the audit log with `failsafe=true` and `failsafe_reason`.
