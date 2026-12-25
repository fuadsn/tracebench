"""Replay a fixed trajectory and evaluate assertions without invoking tools."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from .schema import ToolCall, ToolResponse, Trace, ValidationError
from .suite import ArgumentRule, MockReply, Rules, Suite


@dataclass
class MockRegistry:
    """A call-specific reply takes precedence over a tool-wide reply."""
    by_name: dict[str, MockReply] = field(default_factory=dict)
    by_call: dict[tuple[str, str], MockReply] = field(default_factory=dict)

    def lookup(self, trace_id: str, call: ToolCall) -> MockReply | None:
        if call.call_id is not None:
            reply = self.by_call.get((trace_id, call.call_id))
            if reply is not None:
                return reply
        return self.by_name.get(call.name)


@dataclass
class ReplayEvent:
    call: ToolCall
    response: ToolResponse | None
    source: Literal["recorded", "mock", "missing"]


def replay_trace(trace: Trace, registry: MockRegistry | None = None) -> list[ReplayEvent]:
    events: list[ReplayEvent] = []
    for call, recorded in trace.tool_exchanges():
        override = registry.lookup(trace.trace_id, call) if registry else None
        if override is None:
            event = ReplayEvent(call, recorded, "missing" if recorded is None else "recorded")
        else:
            latency = None if recorded is None else recorded.latency_ms
            response = ToolResponse(call.call_id, call.name, override.output, override.error, latency)
            event = ReplayEvent(call, response, "mock")
        events.append(deepcopy(event))
    return events


@dataclass
class AssertionResult:
    rule: str
    passed: bool
    expected: Any
    actual: Any


@dataclass
class CaseResult:
    trace_id: str
    assertions: list[AssertionResult]
    replay: list[ReplayEvent]

    @property
    def passed(self) -> bool:
        return all(a.passed for a in self.assertions)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


@dataclass
class SuiteResult:
    name: str
    cases: list[CaseResult]

    @property
    def passed_count(self) -> int:
        return sum(case.passed for case in self.cases)

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / len(self.cases) if self.cases else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "passed": self.passed, "passed_count": self.passed_count,
            "case_count": len(self.cases), "pass_rate": self.pass_rate,
            "cases": [case.to_dict() for case in self.cases],
        }


def json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without conflating booleans and numbers."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(v, right[k]) for k, v in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return bool(left == right)


_JSON_TYPES = {
    type(None): "null", bool: "boolean", int: "integer", float: "number",
    str: "string", list: "array", dict: "object",
}


def _argument_checks(rule: ArgumentRule, events: list[ReplayEvent]) -> Iterator[AssertionResult]:
    matching = [e.call.arguments for e in events if e.call.name == rule.tool]
    prefix = f"arguments.{rule.tool}"
    if not matching:
        yield AssertionResult(prefix, False, "at least one call", 0)
    for i, args in enumerate(matching, 1):
        label = f"{prefix}[{i}]"
        if rule.required_keys:
            yield AssertionResult(f"{label}.required_keys", set(rule.required_keys) <= args.keys(),
                                  rule.required_keys, list(args))
        for key, value in rule.equals.items():
            present = {key: args[key]} if key in args else {}
            yield AssertionResult(f"{label}.equals.{key}", json_equal({key: value}, present),
                                  {key: value}, present)
        for key, kind in rule.types.items():
            actual = _JSON_TYPES[type(args[key])] if key in args else "missing"
            matches = actual == kind or (kind == "number" and actual == "integer")
            yield AssertionResult(f"{label}.types.{key}", matches, kind, actual)
        for key, pattern in rule.regex.items():
            arg = args.get(key)
            matches = isinstance(arg, str) and re.search(pattern, arg) is not None
            yield AssertionResult(f"{label}.regex.{key}", matches, pattern, arg)


def _checks(rules: Rules, trace: Trace, events: list[ReplayEvent]) -> Iterator[AssertionResult]:
    names = trace.tool_call_names
    seq = rules.sequence
    if seq is not None:
        if seq.mode == "exact":
            matched = seq.tools == names
        elif seq.mode == "required":
            matched = set(seq.tools) <= set(names)
        else:
            remaining = iter(names)
            matched = all(tool in remaining for tool in seq.tools)
        yield AssertionResult(f"sequence.{seq.mode}", matched, seq.tools, names)

    for args in rules.arguments:
        yield from _argument_checks(args, events)
    if rules.forbidden_tools:
        found = [name for name in names if name in rules.forbidden_tools]
        yield AssertionResult("forbidden_tools", not found, rules.forbidden_tools, found)
    metrics = {
        "max_tokens": trace.total_tokens, "max_steps": trace.step_count,
        "max_latency_ms": trace.total_latency_ms, "max_cost_usd": trace.total_cost_usd,
    }
    for key, limit in rules.budgets.items():
        # A sum such as 0.1 + 0.2 can land one float above the decimal limit.
        bound = math.nextafter(limit, math.inf) if isinstance(limit, float) and limit > 0 else limit
        yield AssertionResult(f"budgets.{key}", metrics[key] <= bound, limit, metrics[key])
    if rules.expected_outcome is not None:
        yield AssertionResult("expected_outcome", trace.outcome == rules.expected_outcome,
                              rules.expected_outcome, trace.outcome)
    output = rules.final_output
    actual = trace.final_output
    if output is not None:
        if output.contains is not None:
            found_text = actual is not None and output.contains in actual
            yield AssertionResult("final_output.contains", found_text, output.contains, actual)
        if output.regex is not None:
            found_match = actual is not None and re.search(output.regex, actual) is not None
            yield AssertionResult("final_output.regex", found_match, output.regex, actual)
        if output.fuzzy is not None:
            fuzzy = output.fuzzy
            ratio = SequenceMatcher(None, fuzzy.text, actual, autojunk=False).ratio() if actual is not None else None
            yield AssertionResult("final_output.fuzzy", ratio is not None and ratio >= fuzzy.min_ratio,
                                  asdict(fuzzy), ratio)
    for tool, expected in rules.responses.items():
        replies = [e.response for e in events if e.call.name == tool]
        if not replies:
            yield AssertionResult(f"responses.{tool}", False, "at least one call", 0)
        for i, response in enumerate(replies, 1):
            actual_reply = MockReply(response.output, response.error) if response is not None else None
            observed = asdict(actual_reply) if actual_reply is not None else None
            yield AssertionResult(f"responses.{tool}[{i}]", json_equal(asdict(expected), observed),
                                  asdict(expected), observed)


def index_traces(traces: Iterable[Trace]) -> dict[str, Trace]:
    result: dict[str, Trace] = {}
    for trace in traces:
        if trace.trace_id in result:
            raise ValidationError(f"duplicate trace_id {trace.trace_id!r}")
        result[trace.trace_id] = trace
    return result


def run_suite(traces: Iterable[Trace], suite: Suite, registry: MockRegistry | None = None) -> SuiteResult:
    if not suite.cases:
        raise ValidationError("cases: expected at least one trace ID")
    by_id = index_traces(traces)
    registry = registry or MockRegistry()
    effective = MockRegistry({**suite.mocks, **registry.by_name}, registry.by_call)
    cases: list[CaseResult] = []
    for trace_id, rules in suite.cases.items():
        trace = by_id.get(trace_id)
        if trace is None:
            cases.append(CaseResult(trace_id, [AssertionResult("trace_present", False, True, False)], []))
            continue
        events = replay_trace(trace, effective)
        assertions = list(_checks(suite.defaults, trace, events))
        assertions.extend(_checks(rules, trace, events))
        if not assertions:
            assertions.append(AssertionResult("trace_present", True, True, True))
        cases.append(CaseResult(trace_id, assertions, events))
    return SuiteResult(suite.name, cases)
