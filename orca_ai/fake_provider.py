"""Deterministic fake LLM provider (Appendix B contract). Do not modify the logic."""
import json, random, time
from dataclasses import dataclass

class LLMError(Exception):
    """Transient provider failure (like a 429/5xx)."""

@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str

MALFORMED_TEXT = "Sure, here's the assessment: tier high, steps: contact caseworker"

class FakeLLMProvider:
    def __init__(self, name, failure_rate=0.0, malformed_rate=0.0, seed=42, sleep=time.sleep):
        self.name = name
        self.failure_rate = failure_rate
        self.malformed_rate = malformed_rate
        self._rng = random.Random(seed)
        self._sleep = sleep

    def complete(self, prompt, case_note):
        self._sleep(0.020)                                   # ~20 ms latency
        if self._rng.random() < self.failure_rate:           # draw 1
            raise LLMError(f"{self.name}: simulated transient failure")
        if self._rng.random() < self.malformed_rate:         # draw 2 (only if no failure)
            text = MALFORMED_TEXT
        else:
            n = case_note.lower()
            if any(k in n for k in ("weapon", "immediate danger", "plan to harm")):
                tier = "Critical"
            elif any(k in n for k in ("unsafe", "missing", "unsupervised")):
                tier = "High"
            elif any(k in n for k in ("follow-up", "check-in", "documentation update")):
                tier = "Low"
            else:
                tier = "Medium"
            body = {
                "urgency_tier": tier,
                "recommended_next_steps": ["Schedule caseworker contact within 24 hours",
                                           "Verify current safety and location"],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.7,
            }
            text = json.dumps(body)        # default separators, do NOT change (word count drives tokens)
        return LLMResponse(text, max(20, len(prompt.split())), max(10, len(text.split())), self.name)
