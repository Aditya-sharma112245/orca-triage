"""Test helpers: scripted provider, JSON builder, fixed clock."""
import json
from datetime import datetime, timezone

from orca_ai.fake_provider import LLMError, LLMResponse

NOSLEEP = lambda s: None
FIXED_TS = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
FIXED_NOW = lambda: FIXED_TS


class ScriptedProvider:
    """Provider that plays back a fixed script of actions."""

    def __init__(self, name: str, script) -> None:
        """Initialize with a provider name and a list of actions."""
        self.name = name
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        """Execute the next scripted action ('fail', str, or callable)."""
        self.calls.append((prompt, case_note))
        if not self.script:
            raise AssertionError(f"{self.name}: script exhausted")
        action = self.script.pop(0)
        if action == "fail":
            raise LLMError(f"{self.name}: simulated transient failure")
        text = action(prompt, case_note) if callable(action) else action
        return LLMResponse(text, max(20, len(prompt.split())), max(10, len(text.split())), self.name)


def valid_json(
    tier: str = "High",
    steps: list[str] | None = None,
    flags: list[str] | None = None,
    confidence: float = 0.7,
    review: bool | None = None,
    **extra,
) -> str:
    """Build a schema-valid model reply as a JSON string."""
    body: dict = {
        "urgency_tier": tier,
        "recommended_next_steps": steps if steps is not None else ["Schedule caseworker contact within 24 hours"],
        "flags": flags if flags is not None else [],
        "confidence": confidence,
    }
    if review is not None:
        body["requires_human_review"] = review
    body.update(extra)
    return json.dumps(body)
