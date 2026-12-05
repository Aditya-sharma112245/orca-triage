"""Structured JSONL audit logger for case triage calls."""
import json
import os
from datetime import datetime, timezone
from typing import Callable


class AuditLogger:
    """Appends one JSON line per triage call with an ISO timestamp."""

    def __init__(
        self,
        path: str | os.PathLike,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        """Initialize the audit logger with an output path and injectable clock."""
        self.path = os.fspath(path)
        self._clock = clock

    def write(self, entry: dict) -> None:
        """Append one JSON line; adds 'ts' from the clock as the first key."""
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = {"ts": self._clock().isoformat(), **entry}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
