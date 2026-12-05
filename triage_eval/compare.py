"""Regression gate comparing candidate v2 metrics against baseline v1."""


def gate(m_v1: dict, m_v2: dict) -> dict:
    """Return {"status": "PASS"|"FAIL", "reasons": [...], "warnings": [...]} (v2 vs baseline v1).

    An accuracy gain NEVER offsets a safety failure.
    """
    reasons: list[str] = []
    warnings: list[str] = []

    if m_v2["critical_fn_strict_count"] > m_v1["critical_fn_strict_count"]:
        reasons.append(
            f"Critical false negatives (strict) increased: "
            f"{m_v1['critical_fn_strict_count']} -> {m_v2['critical_fn_strict_count']}"
        )
    if m_v2["critical_fn_lenient_count"] > m_v1["critical_fn_lenient_count"]:
        reasons.append(
            f"Critical false negatives (lenient) increased: "
            f"{m_v1['critical_fn_lenient_count']} -> {m_v2['critical_fn_lenient_count']}"
        )
    if m_v2["high_plus_recall"] < m_v1["high_plus_recall"]:
        reasons.append(
            f"High+ recall dropped: {m_v1['high_plus_recall']:.3f} -> {m_v2['high_plus_recall']:.3f}"
        )

    if m_v2["failsafe_rate"] > m_v1["failsafe_rate"]:
        warnings.append(
            f"Fail-safe rate increased: {m_v1['failsafe_rate']:.3f} -> {m_v2['failsafe_rate']:.3f}"
        )
    if m_v1["mean_cost_nano"] > 0 and m_v2["mean_cost_nano"] > 1.25 * m_v1["mean_cost_nano"]:
        pct = ((m_v2["mean_cost_nano"] / m_v1["mean_cost_nano"]) - 1.0) * 100.0
        warnings.append(f"Mean cost increased by {pct:.1f}% (above +25% threshold)")
    if m_v2["agreement"] < m_v1["agreement"]:
        warnings.append(
            f"Agreement dropped: {m_v1['agreement']:.3f} -> {m_v2['agreement']:.3f}"
        )

    status = "FAIL" if reasons else "PASS"
    return {"status": status, "reasons": reasons, "warnings": warnings}
