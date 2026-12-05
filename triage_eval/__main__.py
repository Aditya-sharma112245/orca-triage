"""One-command evaluation entry point: python -m triage_eval."""
import argparse
import json
import os
import time

from triage_eval.compare import gate
from triage_eval.metrics import compute_metrics
from triage_eval.report import build_report
from triage_eval.runner import run_eval, run_reliability_sweep


def main(argv: list[str] | None = None) -> int:
    """Run offline evaluation across prompt versions, print report, and save artifacts."""
    parser = argparse.ArgumentParser(description="Run ORCA triage offline evaluation.")
    parser.add_argument("--seeds", type=int, default=100, help="Number of seeds (0..N-1)")
    parser.add_argument("--versions", nargs="+", default=["v1", "v2"], choices=["v1", "v2"])
    parser.add_argument("--max-attempts", type=int, default=3, help="Primary transport max attempts")
    parser.add_argument("--out", default="eval_results", help="Output directory for summaries and report")
    parser.add_argument("--real-sleep", action="store_true", help="Use real time.sleep latency")
    parser.add_argument("--sweep-version", default="v1", choices=["v1", "v2"])
    args = parser.parse_args(argv)
    if args.seeds < 0:
        parser.error("--seeds must be >= 0")

    sleep = time.sleep if args.real_sleep else (lambda s: None)
    os.makedirs(args.out, exist_ok=True)

    results_by_version: dict[str, list[dict]] = {}
    metrics_by_version: dict[str, dict] = {}
    for v in args.versions:
        res = run_eval(
            v,
            range(args.seeds),
            max_attempts=args.max_attempts,
            sleep=sleep,
            audit_dir=args.out,
        )
        m = compute_metrics(res)
        results_by_version[v] = res
        metrics_by_version[v] = m
        with open(os.path.join(args.out, f"summary_{v}.json"), "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=2)

    sweep = run_reliability_sweep(args.sweep_version, range(args.seeds), sleep=sleep)
    verdict = (
        gate(metrics_by_version["v1"], metrics_by_version["v2"])
        if ("v1" in metrics_by_version and "v2" in metrics_by_version)
        else None
    )

    report_text = build_report(
        seeds=args.seeds,
        max_attempts=args.max_attempts,
        metrics_by_version=metrics_by_version,
        results_by_version=results_by_version,
        sweep=sweep,
        sweep_version=args.sweep_version,
        verdict=verdict,
    )
    print(report_text, end="")
    with open(os.path.join(args.out, "eval_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
