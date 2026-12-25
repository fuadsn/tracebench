"""Console entry point. Status 1 is a failed check; status 2 is invalid input."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .diff import DiffResult, Thresholds, compare_runs
from .io import atomic_text_writer, iter_traces, load_traces
from .replay import SuiteResult, run_suite
from .report import generate_report
from .schema import ValidationError
from .suite import load_suite


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tracebench", description="Replay and compare offline agent traces.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate a JSONL run")
    validate.add_argument("traces", type=Path)
    run = commands.add_parser("run", help="replay suite cases and check assertions")
    run.add_argument("traces", type=Path)
    run.add_argument("--suite", type=Path, required=True)
    run.add_argument("--json", action="store_true")
    diff = commands.add_parser("diff", help="compare runs and apply regression gates")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--suite", type=Path)
    diff.add_argument("--max-latency-pct", type=float, help="maximum p95 latency increase (percent)")
    diff.add_argument("--max-cost-pct", type=float, help="maximum total cost increase (percent)")
    diff.add_argument("--max-pass-drop", type=float, help="maximum pass-rate drop (percentage points)")
    diff.add_argument("--max-new-failures", type=int, default=0, help="permitted new failures (default 0)")
    diff.add_argument("--json", action="store_true")
    report = commands.add_parser("report", help="write a standalone HTML report")
    report.add_argument("baseline", type=Path)
    report.add_argument("candidate", type=Path, nargs="?")
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--suite", type=Path)
    return parser


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False)


def _print_suite(result: SuiteResult) -> None:
    print(f"{result.name}: {result.passed_count}/{len(result.cases)} cases passed")
    for case in result.cases:
        print(f"{'PASS' if case.passed else 'FAIL'}  {case.trace_id}")
        for check in case.assertions:
            if not check.passed:
                print(f"      {check.rule}: expected {_json(check.expected)}, got {_json(check.actual)}")


def _print_diff(result: DiffResult) -> None:
    print(f"{'metric':<24} {'baseline':>12} {'candidate':>12} {'delta':>12} {'change':>10}")
    for key, value in result.metrics.items():
        fmt = ".6f" if key.endswith("_usd") else ".2f"
        if isinstance(value.baseline, int) and isinstance(value.candidate, int):
            fmt = "d"
        percent = "n/a" if value.delta_pct is None else f"{value.delta_pct:+.2f}%"
        print(f"{key:<24} {value.baseline:>12{fmt}} {value.candidate:>12{fmt}} "
              f"{value.delta:>+12{fmt}} {percent:>10}")
    for trace in result.traces:
        if trace.diverged:
            print(f"tools  {trace.trace_id} ({trace.status})")
            for call in trace.calls:
                if call.operation == "equal":
                    continue
                old = call.baseline.name if call.baseline else "-"
                new = call.candidate.name if call.candidate else "-"
                print(f"  {call.operation:<10} {old} -> {new}")
                for arg in call.arguments:
                    print(f"    {arg.operation} {arg.path}: {_json(arg.baseline)} -> {_json(arg.candidate)}")
    for reason in result.regressions:
        print(f"REGRESSION  {reason}")
    print(f"gate: {'PASS' if result.passed else 'FAIL'}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            with args.traces.open("rb") as source:
                count = sum(1 for _ in iter_traces(source))
            if not count:
                raise ValidationError("empty run")
            print(f"Validated {count} trace{'s' if count != 1 else ''}.")
            return 0
        suite = load_suite(args.suite) if args.suite else None
        if args.command == "run":
            assert suite is not None
            result = run_suite(load_traces(args.traces), suite)
            if args.json:
                print(_json(result.to_dict()))
            else:
                _print_suite(result)
            return int(not result.passed)
        if args.command == "report":
            inputs = [p.resolve() for p in (args.baseline, args.candidate, args.suite) if p is not None]
            if args.out.resolve() in inputs:
                raise ValidationError("report output must be a different file from its inputs")
            candidate = load_traces(args.candidate) if args.candidate else None
            html = generate_report(load_traces(args.baseline), candidate, suite)
            with atomic_text_writer(args.out) as stream:
                stream.write(html)
            print(f"Wrote {args.out}")
            return 0
        limits = Thresholds(max_latency_pct=args.max_latency_pct, max_cost_pct=args.max_cost_pct,
                            max_pass_drop=args.max_pass_drop, max_new_failures=args.max_new_failures)
        comparison = compare_runs(load_traces(args.baseline), load_traces(args.candidate), suite, limits)
        if args.json:
            print(_json(comparison.to_dict()))
        else:
            _print_diff(comparison)
        return int(not comparison.passed)
    except (OSError, ValueError) as exc:
        print(f"tracebench: {exc}", file=sys.stderr)
        return 2
