"""Thin LLM client with primary retry/backoff, fallback, usage tracking, and fail-safe."""
import time
from dataclasses import dataclass, field
from typing import Callable

from orca_ai.fake_provider import LLMError
from orca_ai.pricing import cost_nano
from orca_ai.usage import CallRecord, UsageTracker


@dataclass
class ClientResult:
    """Result returned by TriageClient.complete()."""

    ok: bool
    text: str | None
    provider: str | None
    input_tokens: int
    output_tokens: int
    cost_nano: int
    used_fallback: bool
    primary_failures: int
    fallback_failures: int
    record: CallRecord | None
    error: str | None
    transport_attempts: list[dict] = field(default_factory=list)


class TriageClient:
    """Provider-agnostic client: anything with .name and .complete(prompt, case_note) -> LLMResponse works."""

    def __init__(
        self,
        primary,
        fallback,
        tracker: UsageTracker | None = None,
        max_attempts: int = 3,
        fallback_attempts: int = 1,
        backoff_base: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the client with primary/fallback providers and retry settings."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if fallback_attempts < 0:
            raise ValueError("fallback_attempts must be >= 0")
        self.primary = primary
        self.fallback = fallback
        self.tracker = tracker if tracker is not None else UsageTracker()
        self.max_attempts = max_attempts
        self.fallback_attempts = fallback_attempts
        self.backoff_base = backoff_base
        self._sleep = sleep

    def complete(
        self,
        prompt: str,
        case_note: str,
        feature: str = "triage",
        session: str = "default",
    ) -> ClientResult:
        """Call primary with retry/backoff, then fallback, returning a ClientResult.

        Fail-safe path: Never raises on provider failure. If all primary attempts and all
        fallback attempts raise LLMError, returns ClientResult(ok=False, text=None,
        provider=None, error='all providers exhausted'). The caller (the triage pipeline)
        turns this into a High-tier, human-review fail-safe record.
        """
        primary_failures = 0
        fallback_failures = 0
        transport_attempts: list[dict] = []

        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.primary.complete(prompt, case_note)
            except LLMError as exc:
                primary_failures += 1
                self.tracker.add(
                    feature=feature,
                    session=session,
                    provider=self.primary.name,
                    input_tokens=0,
                    output_tokens=0,
                    cost_nano=0,
                    ok=False,
                )
                transport_attempts.append(
                    {
                        "provider": self.primary.name,
                        "attempt": attempt,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_nano": 0,
                    }
                )
                if attempt < self.max_attempts:
                    self._sleep(self.backoff_base * (2 ** (attempt - 1)))
                continue

            c_nano = cost_nano(resp.provider, resp.input_tokens, resp.output_tokens)
            rec = self.tracker.add(
                feature=feature,
                session=session,
                provider=resp.provider,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_nano=c_nano,
                ok=True,
            )
            transport_attempts.append(
                {
                    "provider": resp.provider,
                    "attempt": attempt,
                    "ok": True,
                    "error_type": None,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "cost_nano": c_nano,
                }
            )
            return ClientResult(
                ok=True,
                text=resp.text,
                provider=resp.provider,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_nano=c_nano,
                used_fallback=False,
                primary_failures=primary_failures,
                fallback_failures=0,
                record=rec,
                error=None,
                transport_attempts=transport_attempts,
            )

        for attempt in range(1, self.fallback_attempts + 1):
            try:
                resp = self.fallback.complete(prompt, case_note)
            except LLMError as exc:
                fallback_failures += 1
                self.tracker.add(
                    feature=feature,
                    session=session,
                    provider=self.fallback.name,
                    input_tokens=0,
                    output_tokens=0,
                    cost_nano=0,
                    ok=False,
                )
                transport_attempts.append(
                    {
                        "provider": self.fallback.name,
                        "attempt": attempt,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_nano": 0,
                    }
                )
                continue

            c_nano = cost_nano(resp.provider, resp.input_tokens, resp.output_tokens)
            rec = self.tracker.add(
                feature=feature,
                session=session,
                provider=resp.provider,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_nano=c_nano,
                ok=True,
            )
            transport_attempts.append(
                {
                    "provider": resp.provider,
                    "attempt": attempt,
                    "ok": True,
                    "error_type": None,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "cost_nano": c_nano,
                }
            )
            return ClientResult(
                ok=True,
                text=resp.text,
                provider=resp.provider,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_nano=c_nano,
                used_fallback=True,
                primary_failures=primary_failures,
                fallback_failures=fallback_failures,
                record=rec,
                error=None,
                transport_attempts=transport_attempts,
            )

        return ClientResult(
            ok=False,
            text=None,
            provider=None,
            input_tokens=0,
            output_tokens=0,
            cost_nano=0,
            used_fallback=(self.fallback_attempts > 0),
            primary_failures=primary_failures,
            fallback_failures=fallback_failures,
            record=None,
            error="all providers exhausted",
            transport_attempts=transport_attempts,
        )
