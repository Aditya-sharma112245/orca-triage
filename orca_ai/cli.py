"""Command-line entry point for single-case triage."""
import argparse
import json
import time

from orca_ai.audit import AuditLogger
from orca_ai.client import TriageClient
from orca_ai.fake_provider import FakeLLMProvider
from orca_ai.pipeline import TriagePipeline


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run triage, and print the final JSON record."""
    parser = argparse.ArgumentParser(description="Run ORCA case triage on a single note.")
    parser.add_argument("--case-id", required=True, help="Case identifier")
    parser.add_argument("--note", required=True, help="Free-text case intake note")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Prompt version")
    parser.add_argument("--seed", type=int, default=1, help="Base seed for D1 fake providers")
    parser.add_argument("--audit-path", default="logs/audit.jsonl", help="Audit JSONL path")
    parser.add_argument("--real-sleep", action="store_true", help="Use real time.sleep latency")
    args = parser.parse_args(argv)

    sleep = time.sleep if args.real_sleep else (lambda s: None)
    primary = FakeLLMProvider("orca-primary", 0.15, 0.05, seed=args.seed, sleep=sleep)
    fallback = FakeLLMProvider("orca-fallback", 0.02, 0.25, seed=100000 + args.seed, sleep=sleep)
    client = TriageClient(primary, fallback, sleep=sleep)
    pipe = TriagePipeline(
        client,
        prompt_version=args.version,
        audit=AuditLogger(args.audit_path),
        catch_unexpected=True,
    )
    final = pipe.triage(args.case_id, args.note)
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
