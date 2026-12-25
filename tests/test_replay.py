from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tracebench import ToolCall, Trace, ValidationError
from tracebench.replay import MockRegistry, replay_trace, run_suite
from tracebench.suite import MockReply, load_suite, parse_suite

YAML_SUITE = """\
---
name: 'parser: lookup'
defaults:
  forbidden_tools: [edit_file, shell]
  expected_outcome: success
mocks:
  read_file:
    output: {text: 'say ''hello'', #1'}
cases:
  lookup:
    sequence: {mode: exact, tools: [search_code, read_file]}
    arguments:
      - tool: search_code
        equals: {limit: 2}
        required_keys: [query, limit] # both required
        types:
          limit: integer
          query: string
        regex: {query: '^par[a-z]+$'}
    responses:
      read_file:
        output: {text: "say 'hello', #1"}
    budgets:
      max_steps: 3
      max_tokens: 58
      max_latency_ms: 22.0
      max_cost_usd: 6e-3
    final_output:
      contains: src/parse.py
      regex: 'Parser.*py[.]$'
      fuzzy: {text: 'Parser found in src/parse.py!', min_ratio: 0.95}
"""


@pytest.mark.parametrize("suffix", ["yaml", "yml", "json"])
def test_complete_suite(sample: Trace, tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"suite.{suffix}"
    if suffix == "json":
        spec = {
            "name": "parser: lookup", "defaults": {"expected_outcome": "success"},
            "cases": {"lookup": {"sequence": {"mode": "exact", "tools": ["search_code", "read_file"]},
                                 "budgets": {"max_cost_usd": 0.006}}},
        }
        path.write_text(json.dumps(spec), encoding="utf-8")
    else:
        path.write_text(YAML_SUITE, encoding="utf-8")
    suite = load_suite(path)
    result = run_suite([sample], suite)
    assert result.passed and result.passed_count == result.pass_rate == 1
    assert result.to_dict()["cases"][0]["passed"]
    assert result.name == "parser: lookup"
    if suffix != "json":
        case = result.cases[0]
        assert len(case.assertions) == 16
        assert case.replay[1].response is not None
        assert case.replay[1].response.output == {"text": "say 'hello', #1"}


def test_replay_is_repeatable_isolated_and_scoped(sample: Trace) -> None:
    sample.steps[1].tool_calls.append(ToolCall("read_file", {"path": "other"}, "r2"))
    untouched = deepcopy(sample)
    assert [e.source for e in replay_trace(sample)] == ["recorded", "recorded", "missing"]
    registry = MockRegistry({"read_file": MockReply({"value": 2})},
                            {("lookup", "r"): MockReply(error="file unavailable")})
    events = replay_trace(sample, registry)
    assert events == replay_trace(sample, registry)
    assert [e.source for e in events] == ["recorded", "mock", "mock"]
    first, second, third = (e.response for e in events)
    assert first and first.output == ["src/parse.py"] and first.latency_ms == 2
    assert second and second.error == "file unavailable" and second.output is None
    assert third and third.output == {"value": 2}
    first.output.clear()
    third.output.clear()
    assert sample == untouched and registry.by_name["read_file"].output == {"value": 2}


def test_registry_precedence_and_failure_assertions(sample: Trace) -> None:
    suite = parse_suite({"mocks": {"read_file": {"output": None}}, "cases": {"lookup": {
        "responses": {"read_file": {"error": "unavailable"}},
        "expected_outcome": "success",
    }}})
    assert not run_suite([sample], suite).passed
    assert run_suite([sample], suite, MockRegistry({"read_file": MockReply(error="unavailable")})).passed


@pytest.mark.parametrize(("mode", "tools", "passes"), [
    ("exact", ["read_file"], False), ("exact", [], False),
    ("subsequence", ["read_file"], True), ("subsequence", ["read_file", "search_code"], False),
    ("subsequence", ["read_file", "read_file"], False), ("subsequence", [], True),
    ("required", ["read_file", "search_code", "read_file"], True), ("required", ["web"], False),
])
def test_sequence_modes(sample: Trace, mode: str, tools: list[str], passes: bool) -> None:
    suite = parse_suite({"cases": {"lookup": {"sequence": {"mode": mode, "tools": tools}}}})
    result = run_suite([sample], suite)
    assert result.passed == passes
    assert result.cases[0].assertions[0].actual == sample.tool_call_names


def test_budget_and_output_failures(sample: Trace) -> None:
    rules = {
        "budgets": {"max_steps": 2, "max_tokens": 57, "max_latency_ms": 21.9, "max_cost_usd": 0.005},
        "expected_outcome": "timeout", "forbidden_tools": ["read_file"],
        "final_output": {"contains": "parser", "regex": "^OK$", "fuzzy": {"text": "ok", "min_ratio": 0.9}},
    }
    assertions = run_suite([sample], parse_suite({"cases": {"lookup": rules}})).cases[0].assertions
    assert len(assertions) == 9 and not any(a.passed for a in assertions)
    assert all(a.actual is not None for a in assertions)
    sample.final_output = None
    assertions = run_suite([sample], parse_suite({"cases": {"lookup": rules}})).cases[0].assertions
    assert all(a.actual is None and not a.passed for a in assertions if a.rule.startswith("final_output"))


def test_argument_checks_inspect_every_call(sample: Trace) -> None:
    sample.steps[1].tool_calls.append(ToolCall("search_code", {"limit": True, "query": 3}))
    rules = {"arguments": [{"tool": "search_code", "required_keys": ["query", "limit"],
                            "equals": {"limit": 2}, "types": {"limit": "number"}, "regex": {"query": "par"}}]}
    checks = run_suite([sample], parse_suite({"cases": {"lookup": rules}})).cases[0].assertions
    assert [a.rule for a in checks if not a.passed] == [
        "arguments.search_code[2].equals.limit", "arguments.search_code[2].types.limit",
        "arguments.search_code[2].regex.query",
    ]


def test_decimal_budget_boundary(sample: Trace) -> None:
    sample.steps[0].cost_usd, sample.steps[1].cost_usd, sample.steps[2].cost_usd = 0.1, 0.2, 0.0
    suite = parse_suite({"cases": {"lookup": {"budgets": {"max_cost_usd": 0.3}}}})
    assert run_suite([sample], suite).passed
    sample.steps[2].cost_usd = 0.000001
    assert not run_suite([sample], suite).passed


def test_missing_values_and_json_equality(sample: Trace) -> None:
    args = sample.steps[0].tool_calls[0].arguments
    args.update(data=[{"ok": True}], present=None, count=1.0)
    rules = {"arguments": [{"tool": "search_code", "equals": {"data": [{"ok": 1}], "absent": None,
                                                              "present": None, "count": 1},
                            "types": {"absent": "null", "present": "null"},
                            "required_keys": ["absent"]},
                           {"tool": "write", "types": {"data": "array"}}],
             "responses": {"write": {"output": None}}}
    checks = run_suite([sample], parse_suite({"cases": {"lookup": rules}})).cases[0].assertions
    assert {a.rule for a in checks if a.passed} == {
        "arguments.search_code[1].equals.present", "arguments.search_code[1].types.present",
        "arguments.search_code[1].equals.count",
    }
    assert checks[-1].actual == 0


def test_case_selection_presence_and_statistics(sample: Trace) -> None:
    suite = parse_suite({"cases": {"other": {}, "lookup": {}}})
    result = run_suite([sample], suite)
    assert not result.passed and result.pass_rate == 0.5
    assert [c.trace_id for c in result.cases] == ["other", "lookup"]
    assert [c.assertions[0].passed for c in result.cases] == [False, True]
    with pytest.raises(ValidationError, match="duplicate trace_id"):
        run_suite([sample, sample], suite)


@pytest.mark.parametrize(("value", "message"), [
    ({"cases": {}}, "at least one"), ({"tests": []}, "missing field"),
    ({"cases": {"a": {"budget": {}}}}, "unknown field"),
    ({"sequence": {"mode": "unordered", "tools": []}}, "mode"),
    ({"sequence": {"mode": "exact", "tools": "read"}}, "array"),
    ({"arguments": [{"tool": "read", "regex": {"path": "["}}]}, "invalid regex"),
    ({"arguments": [{"tool": "read", "types": {"path": "widget"}}]}, "unknown JSON type"),
    ({"arguments": [{"tool": "read"}]}, "at least one"),
    ({"budgets": {"max_tokens": 1.1}}, "integer"),
    ({"budgets": {"max_latency_ms": -1}}, "nonnegative"),
    ({"final_output": {"fuzzy": {"text": "abc", "min_ratio": 1.1}}}, "ratio"),
    ({"responses": {"read": {"error": "x", "output": None}}}, "exactly one"),
])
def test_bad_suites(value: dict[str, Any], message: str) -> None:
    if "cases" not in value and "tests" not in value:
        value = {"cases": {"a": value}}
    with pytest.raises(ValidationError, match=message):
        parse_suite(value)


@pytest.mark.parametrize(("source", "message"), [
    ("cases: {}\ncases: {}", "line 2: duplicate"), ("cases:\n\ta: {}", "line 2: tabs"),
    ("cases:\n  a: {}\n   ignored: yes", "line 3: unexpected"),
    ("cases: &anchor {}", "unsupported YAML"), ("cases: [a, b", "unterminated"),
    ("cases: {'a': {}, 'a': {}}", "duplicate"), ("\n# only a comment", "empty YAML"),
    ("cases: |\n  text", "unsupported YAML"), ("cases: {'a': 'bad}", "single-quoted"),
])
def test_yaml_subset_rejects_malformed_input(tmp_path: Path, source: str, message: str) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        load_suite(path)


def test_block_lists_and_quoted_delimiters(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text("""\
cases:
  'lookup: 1':
    arguments:
      - tool: read
        required_keys:
          - path
        equals:
          data: [true, null, [2, 3], {label: 'a, # b'}]
""", encoding="utf-8")
    rule = load_suite(path).cases["lookup: 1"].arguments[0]
    assert rule.required_keys == ["path"]
    assert rule.equals["data"] == [True, None, [2, 3], {"label": "a, # b"}]
