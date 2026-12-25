from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from tracebench import ToolCall, Trace, ValidationError, dump_traces
from tracebench.cli import main
from tracebench.diff import MetricDelta, Thresholds, compare_runs
from tracebench.suite import parse_suite


def test_aggregate_metrics_and_interpolated_percentiles(sample: Trace) -> None:
    before: list[Trace] = []
    for i in range(1, 5):
        trace = deepcopy(sample)
        trace.trace_id = str(i)
        trace.steps = trace.steps[:1]
        step = trace.steps[0]
        step.latency_ms, step.prompt_tokens, step.completion_tokens, step.cost_usd = i * 10, i, i + 1, i / 100
        before.append(trace)
    after = deepcopy(before)
    for trace in after:
        trace.steps[0].latency_ms *= 1.2
        trace.steps[0].prompt_tokens += 3
        trace.steps[0].completion_tokens -= 2
        trace.steps[0].cost_usd *= 2
    after[0].outcome = "timeout"
    result = compare_runs(iter(before), reversed(after))
    m = result.metrics
    assert m["latency_p50_ms"] == MetricDelta(25, 30, 5, 20)
    assert m["latency_p95_ms"].baseline == pytest.approx(38.5)
    assert m["latency_p95_ms"].candidate == pytest.approx(46.2)
    assert m["latency_p95_ms"].delta_pct == pytest.approx(20)
    assert m["total_prompt_tokens"].delta == 12 and m["mean_prompt_tokens"].delta == 3
    assert m["total_completion_tokens"].delta == -8 and m["mean_completion_tokens"].delta == -2
    assert m["total_tokens"].delta == 4 and m["mean_tokens"].delta == 1
    assert m["total_cost_usd"].delta == pytest.approx(0.1)
    assert m["mean_cost_usd"].delta == pytest.approx(0.025)
    assert m["total_cost_usd"].delta_pct == pytest.approx(100)
    assert m["pass_rate_pct"] == MetricDelta(100, 75, -25, -25)
    assert result.new_failures == ["1"] and not result.passed
    assert all(not t.diverged for t in result.traces)


def test_gate_thresholds_are_inclusive_and_independent(sample: Trace) -> None:
    slower = deepcopy(sample)
    for step in slower.steps:
        step.latency_ms *= 1.2
        step.cost_usd *= 1.1
    assert compare_runs([sample], [slower], thresholds=Thresholds(20, 10, 0)).passed
    slower.outcome = "failure"
    failed = compare_runs([sample], [slower], thresholds={"max_latency_pct": 19, "max_cost_pct": 9, "max_pass_drop": 99})
    assert len(failed.regressions) == 4
    assert compare_runs([sample], [slower], thresholds=Thresholds(20, 10, 100, 1)).passed


def test_zero_baseline_has_defined_gating_and_valid_json(sample: Trace) -> None:
    before = deepcopy(sample)
    before.steps.clear()
    result = compare_runs([before], [sample], thresholds=Thresholds(999, 999))
    assert len(result.regressions) == 2
    assert all("from zero" in reason for reason in result.regressions)
    assert result.metrics["total_cost_usd"].delta_pct is None
    json.dumps(result.to_dict(), allow_nan=False)
    same = compare_runs([before], [before], thresholds=Thresholds(0, 0, 0))
    assert same.passed and same.metrics["latency_p95_ms"].delta_pct == 0


def test_tool_alignment_and_nested_argument_diffs(sample: Trace) -> None:
    sample.steps[0].tool_calls[0].arguments = {"where": {"a/b~c": [True]}, "limit": None}
    after = deepcopy(sample)
    after.steps[0].tool_calls[0].call_id = "new-run-id"
    after.steps[1].tool_responses[0].call_id = "new-run-id"
    after.steps[0].tool_calls[0].arguments = {"where": {"a/b~c": [1]}, "depth": None}
    after.steps[1].tool_calls[0] = ToolCall("open_dir", {})
    after.steps[1].tool_calls.append(ToolCall("list_files", {}))
    after.steps[2].tool_responses.clear()
    trace = compare_runs([sample], [after]).traces[0]
    assert trace.diverged
    assert [c.operation for c in trace.calls] == ["arguments", "replace", "insert"]
    assert [(c.baseline_index, c.candidate_index) for c in trace.calls] == [(0, 0), (1, 1), (None, 2)]
    assert [(a.path, a.operation) for a in trace.calls[0].arguments] == [
        ("/depth", "add"), ("/limit", "remove"), ("/where/a~1b~0c", "replace"),
    ]
    assert compare_runs([after], [sample]).traces[0].calls[-1].operation == "delete"


def test_repeated_names_and_volatile_ids(sample: Trace) -> None:
    sample.steps[0].tool_calls.append(ToolCall("search_code", {"query": "two"}))
    after = deepcopy(sample)
    after.steps[0].tool_calls[0].call_id = "alt"
    after.steps[1].tool_responses[0].call_id = "alt"
    assert not compare_runs([sample], [after]).traces[0].diverged
    after.steps[0].tool_calls.pop()
    trace = compare_runs([sample], [after]).traces[0]
    assert [c.operation for c in trace.calls].count("delete") == 1


def test_missing_and_added_traces(sample: Trace) -> None:
    candidate = deepcopy(sample)
    candidate.trace_id = "added"
    candidate.outcome = "failed"
    result = compare_runs([sample], [candidate])
    assert [(t.trace_id, t.status) for t in result.traces] == [("added", "added"), ("lookup", "missing")]
    assert result.new_failures == ["added"]
    assert "missing candidate traces: lookup" in result.regressions


def test_suite_pass_rates_use_declared_case_population(sample: Trace) -> None:
    other = deepcopy(sample)
    other.trace_id = "unselected"
    other.outcome = "failure"
    after = deepcopy(sample)
    after.final_output = "no match"
    suite = parse_suite({"cases": {"lookup": {"final_output": {"contains": "Parser"}}, "absent": {}}})
    result = compare_runs([sample, other], [after, other], suite)
    assert result.metrics["pass_rate_pct"] == MetricDelta(50, 0, -50, -100)
    assert result.new_failures == ["lookup"]
    assert result.candidate.suite_result and not result.candidate.suite_result.passed
    assert compare_runs([sample, other], [after, other]).passed


def test_empty_or_duplicate_run(sample: Trace) -> None:
    with pytest.raises(ValidationError, match="baseline run is empty"):
        compare_runs([], [sample])
    with pytest.raises(ValidationError, match="candidate run is empty"):
        compare_runs([sample], [])
    with pytest.raises(ValidationError, match="duplicate trace_id"):
        compare_runs([sample, sample], [sample])


@pytest.mark.parametrize("limits", [
    {"max_pass_drop": 101}, {"max_pass_drop": -1}, {"max_cost_pct": float("nan")},
    {"max_new_failures": 0.5}, {"max_latency_pct": True}, {"typo": 0},
])
def test_invalid_thresholds(sample: Trace, limits: dict[str, int | float]) -> None:
    with pytest.raises(ValidationError):
        compare_runs([sample], [sample], thresholds=limits)


def test_cli_entry_points_and_json(sample: Trace, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline, candidate, suite = (tmp_path / f for f in ("before.jsonl", "after.jsonl", "suite.json"))
    dump_traces([sample], baseline)
    sample.final_output = "unresolved"
    dump_traces([sample], candidate)
    suite.write_text('{"cases":{"lookup":{"final_output":{"contains":"Parser"}}}}', encoding="utf-8")
    valid = subprocess.run([sys.executable, "-m", "tracebench", "validate", str(baseline)],
                           capture_output=True, text=True, check=True)
    assert valid.stdout.strip() == "Validated 1 trace."
    args = ["run", str(candidate), "--suite", str(suite)]
    assert main(args) == 1 and "final_output.contains" in capsys.readouterr().out
    assert main([*args, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["cases"][0]["assertions"][0]["actual"] == "unresolved"
    diff = ["diff", str(baseline), str(candidate), "--suite", str(suite)]
    assert main([*diff, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["new_failures"] == ["lookup"]
    assert main([*diff, "--max-new-failures", "1", "--max-pass-drop", "100"]) == 0
    assert "gate: PASS" in capsys.readouterr().out


def test_cli_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = tmp_path / "bad.jsonl"
    trace.write_text('\n{"trace_id": 2}', encoding="utf-8")
    assert main(["validate", str(trace)]) == 2
    captured = capsys.readouterr()
    assert "line 2:" in captured.err and not captured.out
    assert main(["validate", str(tmp_path / "missing")]) == 2
    trace.write_text("", encoding="utf-8")
    assert main(["validate", str(trace)]) == 2 and "empty run" in capsys.readouterr().err
