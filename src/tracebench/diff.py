"""Run-level metrics, aligned tool-call diffs, and configurable CI gates."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from itertools import zip_longest
from typing import Any, Literal

from .io import nonnegative_int, nonnegative_number, object_fields
from .replay import SuiteResult, index_traces, json_equal, run_suite
from .schema import ToolCall, Trace, ValidationError
from .suite import Suite

Number = int | float
CallOperation = Literal["equal", "arguments", "replace", "insert", "delete"]


@dataclass(frozen=True)
class Thresholds:
    max_latency_pct: float | None = None
    max_cost_pct: float | None = None
    max_pass_drop: float | None = None  # percentage points
    max_new_failures: int = 0

    def __post_init__(self) -> None:
        for key in ("max_latency_pct", "max_cost_pct", "max_pass_drop"):
            value = getattr(self, key)
            if value is not None:
                nonnegative_number(value, key)
        if self.max_pass_drop is not None and self.max_pass_drop > 100:
            raise ValidationError("max_pass_drop: expected 0 to 100 percentage points")
        nonnegative_int(self.max_new_failures, "max_new_failures")


@dataclass(frozen=True)
class MetricDelta:
    baseline: Number
    candidate: Number
    delta: Number
    delta_pct: float | None

    @classmethod
    def between(cls, baseline: Number, candidate: Number) -> MetricDelta:
        delta = candidate - baseline
        pct = 100 * (delta / baseline) if baseline else (0.0 if delta == 0 else None)
        return cls(baseline, candidate, delta, pct)


@dataclass(frozen=True)
class ArgumentChange:
    path: str  # JSON Pointer; arrays are replaced as a unit
    operation: Literal["add", "remove", "replace"]
    baseline: Any
    candidate: Any


def _argument_changes(before: Any, after: Any, path: str = "") -> list[ArgumentChange]:
    changes: list[ArgumentChange] = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            pointer = path + "/" + key.replace("~", "~0").replace("/", "~1")
            if key not in before:
                changes.append(ArgumentChange(pointer, "add", None, after[key]))
            elif key not in after:
                changes.append(ArgumentChange(pointer, "remove", before[key], None))
            else:
                changes.extend(_argument_changes(before[key], after[key], pointer))
    elif not json_equal(before, after):
        changes.append(ArgumentChange(path, "replace", before, after))
    return changes


@dataclass
class CallDiff:
    operation: CallOperation
    baseline_index: int | None
    candidate_index: int | None
    baseline: ToolCall | None
    candidate: ToolCall | None
    arguments: list[ArgumentChange]


@dataclass
class TraceDiff:
    trace_id: str
    status: Literal["matched", "added", "missing"]
    calls: list[CallDiff]

    @property
    def diverged(self) -> bool:
        return self.status != "matched" or any(call.operation != "equal" for call in self.calls)


def _calls(trace: Trace | None) -> list[ToolCall]:
    return [c for step in trace.steps for c in step.tool_calls] if trace else []


def _trace_diff(trace_id: str, baseline: Trace | None, candidate: Trace | None) -> TraceDiff:
    before, after = _calls(baseline), _calls(candidate)
    matcher = SequenceMatcher(None, [c.name for c in before], [c.name for c in after], autojunk=False)
    calls: list[CallDiff] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        for i, j in zip_longest(range(i1, i2), range(j1, j2)):
            old = before[i] if i is not None else None
            new = after[j] if j is not None else None
            args: list[ArgumentChange] = []
            operation: CallOperation
            if old is None:
                operation = "insert"
            elif new is None:
                operation = "delete"
            else:
                args = _argument_changes(old.arguments, new.arguments)
                if tag == "replace":
                    operation = "replace"
                else:
                    operation = "arguments" if args else "equal"
            calls.append(CallDiff(operation, i, j, old, new, args))
    status: Literal["matched", "added", "missing"] = "matched"
    if baseline is None:
        status = "added"
    elif candidate is None:
        status = "missing"
    return TraceDiff(trace_id, status, calls)


def _percentile(ordered: list[float], fraction: float) -> float:
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    return ordered[low] + (rank - low) * (ordered[math.ceil(rank)] - ordered[low])


@dataclass
class RunSummary:
    metrics: dict[str, Number]
    passes: dict[str, bool]
    suite_result: SuiteResult | None


def summarize_run(traces: Sequence[Trace], suite: Suite | None = None) -> RunSummary:
    """Compute percentiles across whole trajectories; every trace has equal weight."""
    if not traces:
        raise ValidationError("cannot summarize an empty run")
    result = run_suite(traces, suite) if suite is not None else None
    if result is None:
        passes = {key: t.outcome == "success" for key, t in index_traces(traces).items()}
    else:
        passes = {case.trace_id: case.passed for case in result.cases}
    count = len(traces)
    latency = sorted(t.total_latency_ms for t in traces)
    prompt = sum(t.total_prompt_tokens for t in traces)
    completion = sum(t.total_completion_tokens for t in traces)
    tokens = prompt + completion
    cost = math.fsum(t.total_cost_usd for t in traces)
    return RunSummary({
        "trace_count": count,
        "latency_p50_ms": _percentile(latency, 0.50),
        "latency_p95_ms": _percentile(latency, 0.95),
        "total_prompt_tokens": prompt, "mean_prompt_tokens": prompt / count,
        "total_completion_tokens": completion, "mean_completion_tokens": completion / count,
        "total_tokens": tokens, "mean_tokens": tokens / count,
        "total_cost_usd": cost, "mean_cost_usd": cost / count,
        "pass_rate_pct": 100 * sum(passes.values()) / len(passes),
    }, passes, result)


@dataclass
class DiffResult:
    baseline: RunSummary
    candidate: RunSummary
    metrics: dict[str, MetricDelta]
    traces: list[TraceDiff]
    new_failures: list[str]
    regressions: list[str]

    @property
    def passed(self) -> bool:
        return not self.regressions

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed, "regressions": self.regressions, "new_failures": self.new_failures,
            "metrics": {key: asdict(value) for key, value in self.metrics.items()},
            "traces": [{**asdict(t), "diverged": t.diverged} for t in self.traces],
        }


def _exceeds(value: float, limit: float) -> bool:
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)


def compare_runs(
    baseline_traces: Iterable[Trace],
    candidate_traces: Iterable[Trace],
    suite: Suite | None = None,
    thresholds: Thresholds | Mapping[str, Number | None] | None = None,
) -> DiffResult:
    if thresholds is None:
        limits = Thresholds()
    elif isinstance(thresholds, Thresholds):
        limits = thresholds
    else:
        fields = object_fields(dict(thresholds), "thresholds", "",
                               "max_latency_pct max_cost_pct max_pass_drop max_new_failures")
        limits = Thresholds(**fields)

    before, after = index_traces(baseline_traces), index_traces(candidate_traces)
    for name, run in (("baseline", before), ("candidate", after)):
        if not run:
            raise ValidationError(f"{name} run is empty")
    baseline = summarize_run(list(before.values()), suite)
    candidate = summarize_run(list(after.values()), suite)
    metrics = {key: MetricDelta.between(value, candidate.metrics[key])
               for key, value in baseline.metrics.items()}
    traces = [_trace_diff(key, before.get(key), after.get(key)) for key in sorted(before.keys() | after.keys())]
    failures = sorted(key for key, passed in candidate.passes.items()
                      if key in after and not passed and (key not in before or baseline.passes.get(key, True)))
    regressions: list[str] = []
    missing = sorted(before.keys() - after.keys())
    if missing:
        regressions.append(f"missing candidate traces: {', '.join(missing)}")
    if len(failures) > limits.max_new_failures:
        regressions.append(f"new failures ({len(failures)} > {limits.max_new_failures}): {', '.join(failures)}")
    for key, label, limit in (
        ("latency_p95_ms", "p95 latency", limits.max_latency_pct),
        ("total_cost_usd", "total cost", limits.max_cost_pct),
    ):
        if limit is None:
            continue
        change = metrics[key]
        if change.delta_pct is None:
            regressions.append(f"{label} increased from zero (limit {limit:g}%)")
        elif _exceeds(change.delta_pct, limit):
            regressions.append(f"{label} increased {change.delta_pct:.2f}% (limit {limit:g}%)")
    drop = -metrics["pass_rate_pct"].delta
    if limits.max_pass_drop is not None and _exceeds(drop, limits.max_pass_drop):
        regressions.append(f"pass rate dropped {drop:.2f} pp (limit {limits.max_pass_drop:g} pp)")
    return DiffResult(baseline, candidate, metrics, traces, failures, regressions)
