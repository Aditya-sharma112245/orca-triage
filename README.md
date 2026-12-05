# ORCA AI Layer — Case Triage Assistant, Guardrails & Evaluation

ORCA's triage layer wraps primary and fallback LLM providers with transient retry/backoff, strict JSON schema validation, clinical-language guardrails, and a non-negotiable `Critical`-tier human-review override. It also provides an offline evaluation harness with asymmetric-risk metrics, cost/reliability instrumentation, and a safety-first regression gate.

## Repository Layout

```text
orca-triage/
  README.md
  DESIGN_BRIEF.md              Part 5 design decisions brief
  requirements.txt
  pytest.ini
  .gitignore
  orca_ai/
    __init__.py
    fake_provider.py           Appendix B deterministic fake provider
    pricing.py                 Integer nano-dollar pricing
    usage.py                   Per-call & cumulative UsageTracker
    client.py                  TriageClient (retry, backoff, fallback, fail-safe)
    schema.py                  Strict JSON schema & flag validation
    guardrail.py               Disallowed clinical-language filter
    prompts.py                 v1/v2 templates, v2 preprocessing, corrective prompt
    audit.py                   JSONL AuditLogger (no note text logged)
    pipeline.py                TriagePipeline & safety invariants
    cli.py                     Single-case CLI entry point
  triage_eval/
    __init__.py
    __main__.py                One-command eval entry point
    dataset.py                 Appendix A 10-case dataset
    metrics.py                 Agreement, Critical FN, High+ recall, loss, cost
    runner.py                  Paired-seed runner & reliability sweep
    compare.py                 Safety-first regression gate
    report.py                  Text report formatter
  tools/
    make_code_dump.py          Generates code_dump.txt for submission
  tests/
    helpers.py
    test_fake_provider.py
    test_pricing_usage.py
    test_client.py
    test_schema.py
    test_guardrail.py
    test_prompts.py
    test_pipeline.py
    test_audit.py
    test_eval_metrics.py
    test_gate.py
    test_eval_numbers.py
  eval_results/                Saved eval outputs (report, summaries, seed-0 audits)
```

## Setup and Run

```bash
pip install -r requirements.txt
python -m orca_ai.cli --case-id C06 --note "Client reported their partner has access to a weapon and recent threats were made."
pytest -q
python -m triage_eval
```

## Provider Configuration

| Provider | `failure_rate` | `malformed_rate` | `$ / 1M input tok` | `$ / 1M output tok` | Seed (for eval seed `s`) |
|---|---|---|---|---|---|
| `orca-primary` | 0.15 | 0.05 | $3.00 | $15.00 | `s` |
| `orca-fallback` | 0.02 | 0.25 | $0.50 | $1.50 | `100000 + s` |

All monetary values are computed in integer **nano-dollars** (`1 USD = 1,000,000,000 nano`; `$1 / 1M tokens = 1,000 nano/token`) and converted to USD only for display.

## How the Pipeline Works

```text
note -> build_prompt -> client.complete (primary x3 w/ backoff -> fallback x1 -> ok=False)
     -> validate schema -> invalid? corrective re-prompt (max 3 billable responses) -> fail-safe High
     -> guardrail (drop clinical steps) -> fallback rule -> confidence rule -> Critical override (LAST)
     -> invariants -> audit line -> final record
```

### Fail-Safe Paths
- **Client level:** If all primary and fallback transport attempts raise `LLMError`, `TriageClient.complete()` does not raise; it returns `ClientResult(ok=False, text=None, provider=None, error="all providers exhausted")`.
- **Pipeline level:** If `client.complete()` returns `ok=False`, if 3 billable responses fail schema validation, or if `catch_unexpected=True` catches an unexpected exception, the pipeline returns the D5 fail-safe record (`urgency_tier="High"`, `recommended_next_steps=["Manual triage required"]`, `flags=["triage_failed", "needs_review"]`, `confidence=0.0`, `requires_human_review=True`) while preserving any already-recorded billable usage in the audit trace.

## Assumptions

- **D1 (Providers):** Primary uses `seed=s` (`0.15` fail, `0.05` malformed); fallback uses `seed=100000+s` (`0.02` fail, `0.25` malformed) so random draws are uncorrelated. CLI default seed is `1`.
- **D2 (Transport retry):** Primary gets `max_attempts=3` total with exponential backoff (`0.1s`, `0.2s`); fallback gets `fallback_attempts=1` with no sleep. Only `LLMError` triggers retry.
- **D3 (Client fail-safe):** Exhausted providers return `ClientResult(ok=False, ...)`, never raise.
- **D4 (Two separate budgets):** Transport retries belong to the client (`LLMError` uses 0 billable slots). Billable responses belong to the pipeline (max 3 per case: 1 initial + 2 corrective re-prompts).
- **D5 (Fail-safe record):** `High` tier (never `Low`), `["Manual triage required"]`, `["triage_failed", "needs_review"]`, `confidence=0.0`, `requires_human_review=True`.
- **D6 (Guardrail strategy):** Drop offending steps, add `clinical_language_removed`, force human review; use `["Manual triage required"]` if all steps are dropped.
- **D7 (Fallback trust):** Responses served by `orca-fallback` add `served_by_fallback` and force `requires_human_review=True`.
- **D8 (Low confidence):** `confidence < 0.5` forces human review (`0.5` does not).
- **D9 (Critical override):** `urgency_tier == "Critical"` forces `requires_human_review=True` and runs **last** on both success and fail-safe paths.
- **D10 (Flag vocabulary):** `MODEL_FLAGS = {"needs_review"}` is the only flag the model may emit; `SYSTEM_FLAGS = {"triage_failed", "clinical_language_removed", "served_by_fallback"}` are system-only and rejected if emitted by the model.
- **D11 (Review/flag invariant):** In every final record, `requires_human_review == ("needs_review" in flags)`.
- **D12 (Tier order):** `Low=0`, `Medium=1`, `High=2`, `Critical=3`.
- **D13 (Asymmetric loss):** Over-triage costs `1 * gap`; under-triage costs `5 * gap`, multiplied by `4` if gold is `Critical`. These weights are explicit assumptions.
- **D14 (Seeds):** Default eval runs 100 seeds varying only provider noise, not note content (not 1,000 independent case samples).
- **D15 (Paired comparison):** `v1` and `v2` share seeds and experience identical provider failure/malformed sequences.
- **D16 (No real sleep in eval):** Eval injects a no-op sleep into both providers and client; `--real-sleep` restores real 20 ms / backoff delays.
- **D17 (Strict JSON):** Output must be a single JSON object; markdown fences or surrounding prose are rejected.
- **D18 (Unexpected exceptions):** Non-`LLMError` exceptions propagate in tests/eval (`catch_unexpected=False`); the CLI sets `catch_unexpected=True` and logs `internal error: <ExceptionClassName>` without exception messages, preserving prior billable usage.
- **D19 (Corrective prompt):** Always built from the original prompt plus only the latest validation errors.
- **D20 (Guardrail word-boundary gap):** `\bdiagnos\w*` does not match `"undiagnosed"` or `"misdiagnosed"`; accepted as a known gap for this stand-in list.
- **Audit fail-loud:** Audit log write failures propagate rather than silently dropping compliance records.
- **Counterfactual fallback savings:** `fallback_savings_nano` compares the token cost of all fallback calls (including malformed ones) against what those same tokens would have cost at primary rates.

## Known Limitations

- The fake provider ignores the prompt, so prompt wording cannot change tiers. `v2`'s accuracy difference comes only from note preprocessing tuned to the fake's keyword rules. This is overfitting to the fake, shown to demonstrate the regression harness, not evidence of a better prompt. Rewriting a caseworker's note is itself a risk in production (it changes what the model sees), which is one more reason `v2` would need review before real use.
- `preprocess_v2` rule 3 does not match `"no immediate danger"` (requires `"concerns"`) and does not handle general negation.
- Only 10 distinct notes (2 `Critical`) exist in Appendix A; seeds vary provider noise only, so sample sizes for safety rates are small.
- The disallowed-term list is an illustrative stand-in, not a full clinical taxonomy.
- No per-call timeout or backoff jitter is implemented (a production client would add both).
- Audit `raw_model_output` is stored without note text, though in production a real LLM could echo note text back, requiring access-controlled audit storage.
- Schema validation cannot catch a schema-valid but clinically wrong tier from a weaker fallback model, which is why fallback-served results always force human review.

## Eval Results (100 Seeds, 1,000 Cases per Version)

| Metric | `v1` | `v2` | Delta |
|---|---|---|---|
| Agreement | 50.0% | 70.0% | +20.0% |
| Critical FN (strict / lenient) | 0/200 / 0/200 | 0/200 / 0/200 | +0 |
| High+ recall | 75.0% | 100.0% | +25.0% |
| Weighted loss (mean) | 1.800 | 0.300 | -1.500 |
| Mean cost / case | $0.000607 | $0.001198 | +97.3% |
| Fallback savings (counterfactual) | $0.000870 | $0.001808 | +$0.000937 |

- **Gate verdict:** `PASS` (no Critical false-negative increase and High+ recall improved), with a **cost warning** (`Mean cost increased by 97.3%`).

### Reliability Sweep (`v1`, 100 Seeds)

| `max_attempts` | Fallback calls | Served by fallback | Fail-safes | Re-prompted | Total cost (nano) |
|---|---|---|---|---|---|
| 1 | 179 | 143 | 3 | 70 | 533,165,500 |
| 2 | 26 | 17 | 2 | 54 | 597,845,000 |
| 3 | 2 | 0 | 0 | 51 | 607,386,000 |

With `max_attempts=3`, the fallback is almost never reached (`0.15^3 ≈ 0.34%` per call); in this 1,000-case run it was called twice and served 0 cases because both responses were malformed and re-prompted back to primary. The sweep at `max_attempts=1` surfaces the reliability/cost trade-off: fallback serves 14.3% of cases and total cost drops ~12%, at the expense of 3 fail-safes vs. 0.

## Tests

The test suite (`pytest -q`, 145 tests) covers:
- **Critical override** (`test_pipeline.py`): explicit `false`, absent field, and survival after guardrail intervention.
- **Schema retry & budgets** (`test_pipeline.py`, `test_schema.py`): corrective re-prompt succeeds, 3-response exhaustion fail-safe, `LLMError` not consuming validation budget, and system-flag spoofing rejection.
- **Guardrail** (`test_guardrail.py`, `test_pipeline.py`): clinical-language removal, `Low`-tier forced review, and pre-guardrail audit capture.
- **Unexpected error trace preservation** (`test_pipeline.py`): `MALFORMED_TEXT` followed by `ValueError` under `catch_unexpected=True` preserves prior billable cost in the audit log.
- **Regression gate & exact numbers** (`test_gate.py`, `test_eval_numbers.py`): `TierStub` demo blocking a 90%-accurate `v2` that misses `Critical` `C06`, paired-noise equivalence, and exact deterministic metrics/sweep verification.
