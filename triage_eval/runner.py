"""Evaluation runner and reliability sweep over seeded providers."""
import os
from typing import Callable

from orca_ai.audit import AuditLogger
from orca_ai.client import TriageClient
from orca_ai.fake_provider import FakeLLMProvider
from orca_ai.pipeline import TriagePipeline
from orca_ai.pricing import cost_nano
from orca_ai.usage import UsageTracker
from triage_eval.dataset import CASES
from triage_eval.metrics import compute_metrics


def default_factory(seed: int, sleep: Callable[[float], None]):
    """Build the D1 primary/fallback pair for one seed (both get the injected sleep)."""
    return (
        FakeLLMProvider("orca-primary", 0.15, 0.05, seed=seed, sleep=sleep),
        FakeLLMProvider("orca-fallback", 0.02, 0.25, seed=100000 + seed, sleep=sleep),
    )


def run_eval(
    version: str,
    seeds,
    provider_factory=None,
    max_attempts: int = 3,
    sleep: Callable[[float], None] = lambda s: None,
    audit_dir: str | None = None,
    audit_seeds: tuple[int, ...] = (0,),
) -> list[dict]:
    """Triage all 10 notes for each seed; return one metric-input dict per case."""
    factory = provider_factory or (lambda s: default_factory(s, sleep))
    if audit_dir:
        os.makedirs(audit_dir, exist_ok=True)
        audit_path = os.path.join(audit_dir, f"audit_{version}.jsonl")
        if os.path.exists(audit_path):
            os.remove(audit_path)

    results: list[dict] = []
    for s in seeds:
        primary, fallback = factory(s)
        tracker = UsageTracker()
        client = TriageClient(primary, fallback, tracker=tracker, max_attempts=max_attempts, sleep=sleep)
        audit = (
            AuditLogger(os.path.join(audit_dir, f"audit_{version}.jsonl"))
            if (audit_dir and s in audit_seeds)
            else None
        )
        pipe = TriagePipeline(client, prompt_version=version, audit=audit, session=f"{version}-seed{s}")
        for case in CASES:
            final = pipe.triage(case["id"], case["note"])
            t = pipe.last_trace
            assert t is not None
            fb_cost = sum(a["cost_nano"] for a in t["attempts"] if a["provider"] == "orca-fallback")
            fb_at_primary = sum(
                cost_nano("orca-primary", a["input_tokens"], a["output_tokens"])
                for a in t["attempts"]
                if a["provider"] == "orca-fallback"
            )
            results.append(
                {
                    "seed": s,
                    "case_id": case["id"],
                    "gold": case["gold"],
                    "pred": final["urgency_tier"],
                    "failsafe": t["failsafe"],
                    "failsafe_reason": t["failsafe_reason"],
                    "served_by": t["served_by"],
                    "used_fallback": t["used_fallback"],
                    "fallback_calls": t["fallback_calls"],
                    "retry_happened": t["retry_happened"],
                    "responses": t["responses"],
                    "input_tokens": t["input_tokens"],
                    "output_tokens": t["output_tokens"],
                    "cost_nano": t["cost_nano"],
                    "wasted_cost_nano": t["wasted_cost_nano"],
                    "fallback_cost_nano": fb_cost,
                    "fallback_cost_at_primary_rates_nano": fb_at_primary,
                }
            )
        assert tracker.grand_total()["cost_nano"] == sum(r["cost_nano"] for r in results if r["seed"] == s)
    return results


def run_reliability_sweep(
    version: str,
    seeds,
    attempts_list: tuple[int, ...] = (1, 2, 3),
    sleep: Callable[[float], None] = lambda s: None,
) -> list[dict]:
    """For each max_attempts, return fallback/cost/fail-safe figures."""
    sweep: list[dict] = []
    for attempts in attempts_list:
        res = run_eval(version, seeds, max_attempts=attempts, sleep=sleep)
        m = compute_metrics(res)
        sweep.append(
            {
                "max_attempts": attempts,
                "fallback_calls": m["fallback_calls"],
                "fallback_served_count": m["fallback_served_count"],
                "fallback_served_share": m["fallback_served_share"],
                "failsafe_count": m["failsafe_count"],
                "retry_count": m["retry_count"],
                "mean_cost_usd": m["mean_cost_usd"],
                "total_cost_nano": m["total_cost_nano"],
            }
        )
    return sweep
