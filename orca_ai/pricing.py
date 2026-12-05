"""Per-token prices in integer nano-dollars."""

# nano-dollars per token = ($ per 1M tokens) * 1000
RATES_NANO = {
    "orca-primary": {"in": 3000, "out": 15000},   # $3.00 / $15.00 per 1M
    "orca-fallback": {"in": 500, "out": 1500},    # $0.50 / $1.50 per 1M
}


def cost_nano(provider: str, input_tokens: int, output_tokens: int) -> int:
    """Return the integer nano-dollar cost; KeyError for an unknown provider."""
    r = RATES_NANO[provider]
    return input_tokens * r["in"] + output_tokens * r["out"]


def nano_to_usd(n: int) -> float:
    """Convert nano-dollars to USD (display only)."""
    return n / 1e9
