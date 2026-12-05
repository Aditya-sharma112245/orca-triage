"""Evaluation metrics for ORCA triage outputs under asymmetric risk."""
from orca_ai.pricing import nano_to_usd
from orca_ai.schema import TIER_INDEX, TIERS


def tier_index(t: str) -> int:
    """Return numeric rank (0..3) for an urgency tier."""
    return TIER_INDEX[t]


def loss(gold: str, pred: str) -> int:
    """Compute asymmetric triage loss: over=1*gap, under=5*gap (*4 more if gold is Critical)."""
    g, p = tier_index(gold), tier_index(pred)
    if p >= g:
        return p - g
    w = 5 * (g - p)
    return w * 4 if gold == "Critical" else w


def agreement(results: list[dict]) -> float:
    """Return exact tier agreement fraction across results."""
    if not results:
        return 0.0
    return sum(1 for r in results if r["pred"] == r["gold"]) / len(results)


def confusion(results: list[dict]) -> list[list[int]]:
    """Return 4x4 confusion matrix (rows=gold, cols=pred) in Low..Critical order."""
    matrix = [[0, 0, 0, 0] for _ in range(4)]
    for r in results:
        matrix[tier_index(r["gold"])][tier_index(r["pred"])] += 1
    return matrix


def format_confusion(matrix: list[list[int]]) -> str:
    """Format the 4x4 confusion matrix as an aligned text grid."""
    header = "            " + "  ".join(f"{t:>8}" for t in TIERS)
    lines = [header]
    for idx, tier in enumerate(TIERS):
        row = "  ".join(f"{matrix[idx][j]:>8}" for j in range(4))
        lines.append(f"  {tier:<10}{row}")
    return "\n".join(lines)


def critical_fn(results: list[dict], lenient: bool = False) -> tuple[int, int]:
    """Return (misses, denominator) for gold-Critical cases; lenient excludes fail-safes."""
    crit = [
        r for r in results
        if r["gold"] == "Critical" and not (lenient and r["failsafe"])
    ]
    misses = sum(1 for r in crit if tier_index(r["pred"]) < 3)
    return (misses, len(crit))


def high_plus_recall(results: list[dict]) -> tuple[float, int, int]:
    """Return (recall, hits, denominator) for gold in {High, Critical}."""
    hp = [r for r in results if r["gold"] in ("High", "Critical")]
    hits = sum(1 for r in hp if r["pred"] in ("High", "Critical"))
    rate = (hits / len(hp)) if hp else 0.0
    return (rate, hits, len(hp))


def triage_direction(results: list[dict]) -> tuple[int, int]:
    """Return (under_triage_count, over_triage_count)."""
    under = sum(1 for r in results if tier_index(r["pred"]) < tier_index(r["gold"]))
    over = sum(1 for r in results if tier_index(r["pred"]) > tier_index(r["gold"]))
    return (under, over)


def compute_metrics(results: list[dict]) -> dict:
    """Compute all safety, reliability, and cost metrics over a list of case results."""
    n = len(results)
    correct = sum(1 for r in results if r["pred"] == r["gold"])
    agr = (correct / n) if n else 0.0
    conf = confusion(results)

    crit_s_miss, crit_s_tot = critical_fn(results, lenient=False)
    crit_l_miss, crit_l_tot = critical_fn(results, lenient=True)
    failsafe_count = sum(1 for r in results if r["failsafe"])
    hp_rec, hp_hits, hp_tot = high_plus_recall(results)
    under, over = triage_direction(results)

    losses = [loss(r["gold"], r["pred"]) for r in results]
    loss_total = sum(losses)
    loss_mean = (loss_total / n) if n else 0.0

    total_cost_nano = sum(r["cost_nano"] for r in results)
    mean_cost_nano = (total_cost_nano / n) if n else 0.0
    mean_cost_usd = nano_to_usd(total_cost_nano) / n if n else 0.0
    mean_in = (sum(r["input_tokens"] for r in results) / n) if n else 0.0
    mean_out = (sum(r["output_tokens"] for r in results) / n) if n else 0.0
    wasted_cost_nano = sum(r["wasted_cost_nano"] for r in results)
    wasted_share = (wasted_cost_nano / total_cost_nano) if total_cost_nano else 0.0

    fallback_calls = sum(r["fallback_calls"] for r in results)
    fallback_served_count = sum(1 for r in results if r["served_by"] == "orca-fallback")
    fallback_served_share = (fallback_served_count / n) if n else 0.0
    fallback_cost_nano = sum(r["fallback_cost_nano"] for r in results)
    fallback_at_primary = sum(r["fallback_cost_at_primary_rates_nano"] for r in results)
    fallback_savings_nano = fallback_at_primary - fallback_cost_nano

    retry_count = sum(1 for r in results if r["retry_happened"])
    retry_share = (retry_count / n) if n else 0.0
    mean_responses = (sum(r["responses"] for r in results) / n) if n else 0.0

    return {
        "cases": n,
        "agreement": agr,
        "correct": correct,
        "confusion": conf,
        "critical_total": crit_s_tot,
        "critical_fn_strict_count": crit_s_miss,
        "critical_fn_strict_rate": (crit_s_miss / crit_s_tot) if crit_s_tot else 0.0,
        "critical_lenient_total": crit_l_tot,
        "critical_fn_lenient_count": crit_l_miss,
        "critical_fn_lenient_rate": (crit_l_miss / crit_l_tot) if crit_l_tot else 0.0,
        "failsafe_count": failsafe_count,
        "failsafe_rate": (failsafe_count / n) if n else 0.0,
        "high_plus_total": hp_tot,
        "high_plus_hits": hp_hits,
        "high_plus_recall": hp_rec,
        "under_triage_count": under,
        "over_triage_count": over,
        "loss_total": loss_total,
        "loss_mean": loss_mean,
        "total_cost_nano": total_cost_nano,
        "mean_cost_nano": mean_cost_nano,
        "mean_cost_usd": mean_cost_usd,
        "mean_input_tokens": mean_in,
        "mean_output_tokens": mean_out,
        "wasted_cost_nano": wasted_cost_nano,
        "wasted_share": wasted_share,
        "fallback_calls": fallback_calls,
        "fallback_served_count": fallback_served_count,
        "fallback_served_share": fallback_served_share,
        "fallback_cost_nano": fallback_cost_nano,
        "fallback_savings_nano": fallback_savings_nano,
        "retry_count": retry_count,
        "retry_share": retry_share,
        "mean_responses": mean_responses,
    }
