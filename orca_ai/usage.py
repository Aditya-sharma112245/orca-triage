"""Per-call and cumulative token usage tracking."""
from dataclasses import dataclass

_VALID_GROUP_BY = ("feature", "session", "provider")


@dataclass
class CallRecord:
    """Single provider call record (billable or failed)."""

    feature: str
    session: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_nano: int
    ok: bool
    wasted: bool = False


class UsageTracker:
    """Tracks all provider calls and computes cumulative totals on demand."""

    def __init__(self) -> None:
        """Initialize an empty usage tracker."""
        self.records: list[CallRecord] = []

    def add(self, **kw) -> CallRecord:
        """Create, store, and return a CallRecord."""
        rec = CallRecord(**kw)
        self.records.append(rec)
        return rec

    def _summarize(self, recs: list[CallRecord]) -> dict:
        """Aggregate usage metrics for a list of CallRecords."""
        return {
            "calls": len(recs),
            "failed_calls": sum(1 for r in recs if not r.ok),
            "input_tokens": sum(r.input_tokens for r in recs),
            "output_tokens": sum(r.output_tokens for r in recs),
            "cost_nano": sum(r.cost_nano for r in recs),
            "wasted_cost_nano": sum(r.cost_nano for r in recs if r.wasted),
        }

    def totals(self, by: str = "feature") -> dict[str, dict]:
        """Return aggregated usage grouped by 'feature', 'session', or 'provider'."""
        if by not in _VALID_GROUP_BY:
            raise ValueError(f"invalid group-by field: {by}")
        grouped: dict[str, list[CallRecord]] = {}
        for r in self.records:
            key = getattr(r, by)
            grouped.setdefault(key, []).append(r)
        return {k: self._summarize(v) for k, v in grouped.items()}

    def grand_total(self) -> dict:
        """Return aggregated usage across all recorded calls."""
        return self._summarize(self.records)
