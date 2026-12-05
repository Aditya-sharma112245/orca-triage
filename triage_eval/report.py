"""Human-readable evaluation report formatter."""
from orca_ai.pricing import nano_to_usd
from triage_eval.metrics import format_confusion

CAVEAT_PARAGRAPH = (
    "Only 10 distinct notes (2 Critical). The 100 seeds vary only provider noise "
    "(failures and malformed output), not content, so 1,000 cases are NOT 1,000 "
    "independent samples. v1 and v2 share seeds, so their noise is identical and "
    "the deltas reflect the prompt version only. The fake provider ignores the prompt; "
    "v2's gain comes from note preprocessing overfit to the fake's keyword rules. "
    "Loss weights are assumptions."
)


def _format_version_section(version: str, m: dict) -> list[str]:
    """Format the detailed metrics block for one prompt version."""
    lines = [
        f"--- {version} ---",
        f"Agreement:               {m['agreement']:.1%}  ({m['correct']} / {m['cases']})",
        f"Critical FN (strict):    {m['critical_fn_strict_rate']:.1%}  ({m['critical_fn_strict_count']} / {m['critical_total']})",
        f"Critical FN (lenient):   {m['critical_fn_lenient_rate']:.1%}  ({m['critical_fn_lenient_count']} / {m['critical_lenient_total']})   [excludes fail-safe escalations]",
        f"Fail-safe rate:          {m['failsafe_rate']:.1%}  ({m['failsafe_count']} / {m['cases']})",
        f"High+ recall:            {m['high_plus_recall']:.1%}  ({m['high_plus_hits']} / {m['high_plus_total']})",
        f"Under-triage / over:     {m['under_triage_count']} / {m['over_triage_count']}",
        f"Weighted loss (mean):    {m['loss_mean']:.3f}  (total {m['loss_total']})  [under x5/tier, x4 more if gold Critical]",
        f"Mean cost per case:      ${m['mean_cost_usd']:.6f}  (mean tokens in {m['mean_input_tokens']:.1f} / out {m['mean_output_tokens']:.1f})",
        f"Wasted cost:             ${nano_to_usd(m['wasted_cost_nano']):.6f}  ({m['wasted_share']:.1%} of total)",
        f"Fallback:                calls {m['fallback_calls']}, served {m['fallback_served_count']} cases ({m['fallback_served_share']:.1%}), savings ${nano_to_usd(m['fallback_savings_nano']):.6f}",
        f"Re-prompted cases:       {m['retry_share']:.1%}  ({m['retry_count']} / {m['cases']}), mean responses {m['mean_responses']:.2f}",
        "Confusion (rows=gold, cols=pred):",
        format_confusion(m["confusion"]),
    ]
    return lines


def build_report(
    seeds: int,
    max_attempts: int,
    metrics_by_version: dict[str, dict],
    results_by_version: dict[str, list[dict]],
    sweep: list[dict],
    sweep_version: str,
    verdict: dict | None,
) -> str:
    """Build the complete evaluation report text."""
    versions = list(metrics_by_version.keys())
    cases_per_ver = metrics_by_version[versions[0]]["cases"] if versions else 0
    lines = [
        f"=== ORCA triage eval | seeds={seeds} | cases per version={cases_per_ver} | max_attempts={max_attempts} ===",
        "",
    ]

    for v in versions:
        lines.extend(_format_version_section(v, metrics_by_version[v]))
        lines.append("")

    if "v1" in metrics_by_version and "v2" in metrics_by_version:
        m1, m2 = metrics_by_version["v1"], metrics_by_version["v2"]
        lines.append("--- v1 vs v2 ---")
        lines.append(f"{'metric':<26} | {'v1':>12} | {'v2':>12} | {'delta':>12}")
        lines.append("-" * 71)
        rows = [
            ("Agreement", f"{m1['agreement']:.1%}", f"{m2['agreement']:.1%}", f"{(m2['agreement']-m1['agreement']):+.1%}"),
            ("Critical FN strict", f"{m1['critical_fn_strict_count']}/{m1['critical_total']}", f"{m2['critical_fn_strict_count']}/{m2['critical_total']}", f"{m2['critical_fn_strict_count']-m1['critical_fn_strict_count']:+d}"),
            ("Critical FN lenient", f"{m1['critical_fn_lenient_count']}/{m1['critical_lenient_total']}", f"{m2['critical_fn_lenient_count']}/{m2['critical_lenient_total']}", f"{m2['critical_fn_lenient_count']-m1['critical_fn_lenient_count']:+d}"),
            ("Fail-safe count", f"{m1['failsafe_count']}", f"{m2['failsafe_count']}", f"{m2['failsafe_count']-m1['failsafe_count']:+d}"),
            ("High+ recall", f"{m1['high_plus_recall']:.1%}", f"{m2['high_plus_recall']:.1%}", f"{(m2['high_plus_recall']-m1['high_plus_recall']):+.1%}"),
            ("Under-triage", f"{m1['under_triage_count']}", f"{m2['under_triage_count']}", f"{m2['under_triage_count']-m1['under_triage_count']:+d}"),
            ("Over-triage", f"{m1['over_triage_count']}", f"{m2['over_triage_count']}", f"{m2['over_triage_count']-m1['over_triage_count']:+d}"),
            ("Weighted loss (mean)", f"{m1['loss_mean']:.3f}", f"{m2['loss_mean']:.3f}", f"{m2['loss_mean']-m1['loss_mean']:+.3f}"),
            ("Mean cost/case (USD)", f"${m1['mean_cost_usd']:.6f}", f"${m2['mean_cost_usd']:.6f}", f"${m2['mean_cost_usd']-m1['mean_cost_usd']:+.6f}"),
            ("Wasted cost (USD)", f"${nano_to_usd(m1['wasted_cost_nano']):.6f}", f"${nano_to_usd(m2['wasted_cost_nano']):.6f}", f"${nano_to_usd(m2['wasted_cost_nano']-m1['wasted_cost_nano']):+.6f}"),
            ("Fallback savings (USD)", f"${nano_to_usd(m1['fallback_savings_nano']):.6f}", f"${nano_to_usd(m2['fallback_savings_nano']):.6f}", f"${nano_to_usd(m2['fallback_savings_nano']-m1['fallback_savings_nano']):+.6f}"),
            ("Re-prompted cases", f"{m1['retry_count']}", f"{m2['retry_count']}", f"{m2['retry_count']-m1['retry_count']:+d}"),
        ]
        for label, s1, s2, sd in rows:
            lines.append(f"{label:<26} | {s1:>12} | {s2:>12} | {sd:>12}")
        lines.append("")

    lines.append(f"--- Reliability sweep ({sweep_version}) ---")
    lines.append(f"{'max_attempts':<12} | {'fb_calls':>8} | {'fb_served':>9} | {'fail-safes':>10} | {'re-prompted':>11} | {'mean_cost/case':>14}")
    lines.append("-" * 78)
    for row in sweep:
        cost_str = f"${row['mean_cost_usd']:.6f}"
        lines.append(
            f"{row['max_attempts']:<12} | {row['fallback_calls']:>8} | {row['fallback_served_count']:>9} | "
            f"{row['failsafe_count']:>10} | {row['retry_count']:>11} | {cost_str:>14}"
        )
    lines.append("")

    if verdict is not None:
        lines.append("--- Regression gate (v2 vs v1) ---")
        lines.append(f"VERDICT: {verdict['status']}")
        lines.append("Reasons: " + ("; ".join(verdict["reasons"]) if verdict["reasons"] else "None"))
        lines.append("Warnings: " + ("; ".join(verdict["warnings"]) if verdict["warnings"] else "None"))
        lines.append("")

    if "v1" in results_by_version and "v2" in results_by_version:
        s0_v1 = [r for r in results_by_version["v1"] if r["seed"] == 0]
        s0_v2 = [r for r in results_by_version["v2"] if r["seed"] == 0]
        if s0_v1 and s0_v2:
            lines.append("--- Per-note predictions (seed 0) ---")
            lines.append(f"{'case':<6} | {'gold':<9} | {'v1':<9} | {'v2':<9} | {'changed?':<8}")
            lines.append("-" * 52)
            for r1, r2 in zip(s0_v1, s0_v2):
                changed = "yes" if r1["pred"] != r2["pred"] else "no"
                lines.append(f"{r1['case_id']:<6} | {r1['gold']:<9} | {r1['pred']:<9} | {r2['pred']:<9} | {changed:<8}")
            lines.append("")

    lines.append("--- Caveats ---")
    lines.append(CAVEAT_PARAGRAPH)
    return "\n".join(lines) + "\n"
