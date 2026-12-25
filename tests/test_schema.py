from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from tracebench import (
    ToolCall,
    ToolResponse,
    Trace,
    ValidationError,
    dump_traces,
    iter_traces,
    load_traces,
    validate_trace,
)


def test_totals_and_round_trip(sample: Trace, tmp_path: Path) -> None:
    assert sample.total_latency_ms == 22
    assert (sample.total_prompt_tokens, sample.total_completion_tokens, sample.total_tokens) == (46, 12, 58)
    assert sample.total_cost_usd == pytest.approx(0.006)
    assert sample.tool_call_names == ["search_code", "read_file"]
    assert sample.step_count == 3
    path = tmp_path / "run.jsonl"
    dump_traces([sample], path)
    first = path.read_bytes()
    assert len(first.splitlines()) == 1
    assert json.loads(first)["metadata"]["revision"] == "α"
    assert load_traces(path) == [sample]
    dump_traces(load_traces(path), path)
    assert path.read_bytes() == first


def test_empty_trajectory_and_nulls(sample: Trace) -> None:
    sample.steps.clear()
    sample.model = sample.final_output = None
    assert validate_trace(asdict(sample)) == sample
    assert sample.total_tokens == sample.total_cost_usd == sample.total_latency_ms == 0
    assert list(iter_traces([])) == []


def test_streaming_and_physical_line_numbers(sample: Trace) -> None:
    line = json.dumps(asdict(sample))
    stream = iter_traces([line, " ", line])
    assert next(stream) == sample
    with pytest.raises(ValidationError, match="line 3: duplicate trace_id 'lookup'"):
        next(stream)


@pytest.mark.parametrize(("line", "message"), [
    ("{oops", "Expecting property"), (b"\xff", "utf-8"),
    ('{"a":0,"a":1}', "duplicate key"), ("[]", "expected object"),
    ('{"a":NaN}', "invalid JSON number"), ('{"a":1e400}', "finite JSON"),
    ('{"a":-Infinity}', "invalid JSON number"),
])
def test_invalid_lines(line: str | bytes, message: str) -> None:
    with pytest.raises(ValidationError, match=f"line 2: .*{message}"):
        list(iter_traces(["", line]))


@pytest.mark.parametrize(("field", "value"), [
    ("prompt_tokens", True), ("completion_tokens", 3.5), ("completion_tokens", -1),
    ("latency_ms", "1"), ("latency_ms", True), ("cost_usd", -0.1),
    ("index", -1), ("role", "  "), ("content", {}), ("tool_calls", {}),
    ("tool_responses", None),
])
def test_invalid_steps(sample: Trace, field: str, value: Any) -> None:
    raw = asdict(sample)
    raw["steps"][0][field] = value
    with pytest.raises(ValidationError, match=rf"line 4: steps\[0\].{field}:"):
        list(iter_traces(["", " ", "", json.dumps(raw)]))


@pytest.mark.parametrize(("field", "value"), [
    ("trace_id", ""), ("task", None), ("outcome", []), ("model", False),
    ("steps", {}), ("final_output", 2), ("metadata", []),
])
def test_invalid_trace_fields(sample: Trace, field: str, value: Any) -> None:
    raw = asdict(sample)
    raw[field] = value
    with pytest.raises(ValidationError, match=field):
        validate_trace(raw)


def test_required_and_unknown_fields(sample: Trace) -> None:
    raw = asdict(sample)
    del raw["steps"][0]["cost_usd"]
    with pytest.raises(ValidationError, match="missing field 'cost_usd'"):
        validate_trace(raw)
    raw = asdict(sample)
    raw["steps"][0]["tool_calls"][0]["args"] = {}
    with pytest.raises(ValidationError, match="unknown field 'args'"):
        validate_trace(raw)


def test_finite_supported_json_values(sample: Trace) -> None:
    raw = asdict(sample)
    raw["metadata"]["bad"] = [float("inf")]
    with pytest.raises(ValidationError, match=r"metadata.bad\[0\]"):
        validate_trace(raw)
    raw["metadata"] = {3: 5}
    with pytest.raises(ValidationError, match="string keys"):
        validate_trace(raw)
    raw["metadata"] = {"bytes": b"hi"}
    with pytest.raises(ValidationError, match="JSON value"):
        validate_trace(raw)


def test_increasing_indices(sample: Trace) -> None:
    sample.steps[1].index = 0
    with pytest.raises(ValidationError, match="strictly increasing"):
        validate_trace(asdict(sample))


def test_optional_response_fields_and_call_id(sample: Trace) -> None:
    raw = asdict(sample)
    del raw["steps"][0]["tool_calls"][0]["call_id"]
    response = raw["steps"][1]["tool_responses"][0]
    response["call_id"] = None
    del response["latency_ms"], response["error"]
    trace = validate_trace(raw)
    assert trace.tool_exchanges()[0][1] == ToolResponse(None, "search_code", ["src/parse.py"])


def test_ordered_pairing_with_parallel_calls(sample: Trace) -> None:
    first = sample.steps[0]
    first.tool_calls = [ToolCall("read", {}, str(i)) for i in range(4)]
    first.tool_responses = [
        ToolResponse("1", "read", "one"), ToolResponse(None, "read", "zero"),
        ToolResponse(None, "read", "two"),
    ]
    sample.steps = [first]
    pairs = validate_trace(asdict(sample)).tool_exchanges()
    assert [r.output if r is not None else None for _, r in pairs] == ["zero", "one", "two", None]


@pytest.mark.parametrize(("change", "message"), [
    ("call", "duplicate call_id"), ("id", "unknown call_id"), ("name", "expected 'search_code'"),
    ("duplicate", "duplicate response"), ("orphan", "no pending call"),
])
def test_invalid_response_linkage(sample: Trace, change: str, message: str) -> None:
    response = sample.steps[1].tool_responses[0]
    if change == "call":
        sample.steps[1].tool_calls[0].call_id = "s"
    elif change == "id":
        response.call_id = "missing"
    elif change == "name":
        response.name = "read_file"
    elif change == "duplicate":
        sample.steps[1].tool_responses.append(response)
    else:
        response.call_id, response.name = None, "unknown"
    with pytest.raises(ValidationError, match=message):
        validate_trace(asdict(sample))


def test_failed_write_preserves_file(sample: Trace, tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_bytes(b"original")
    with pytest.raises(ValidationError, match="line 2: duplicate trace_id"):
        dump_traces([sample, sample], path)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]
