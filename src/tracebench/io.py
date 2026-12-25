"""Strict JSON decoding and one-trace-per-line I/O."""

from __future__ import annotations

import json
import math
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any, NoReturn

from .schema import ToolCall, ToolResponse, Trace, TraceStep, ValidationError


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> NoReturn:
    raise ValidationError(f"invalid JSON number {value}")


def decode_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def check_json_value(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError(f"{path}: expected string keys")
            check_json_value(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            check_json_value(item, f"{path}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{path}: expected finite JSON number")
    elif value is not None and not isinstance(value, (bool, str, int, float)):
        raise ValidationError(f"{path}: expected a JSON value")


def object_fields(value: Any, path: str, required: str, optional: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{path}: expected object")
    missing = set(required.split()).difference(value)
    unknown = value.keys() - set((required + " " + optional).split())
    if missing:
        raise ValidationError(f"{path}: missing field {min(missing)!r}")
    if unknown:
        raise ValidationError(f"{path}: unknown field {min(unknown)!r}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{path}: expected nonempty string")
    return value


def _nullable_text(value: Any, path: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValidationError(f"{path}: expected string or null")
    return value


def _dict(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{path}: expected object")
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"{path}: expected array")
    return value


def nonnegative_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValidationError(f"{path}: expected nonnegative finite number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValidationError(f"{path}: expected nonnegative finite number")
    return number


def nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{path}: expected nonnegative integer")
    return value


def _call(raw: Any, path: str) -> ToolCall:
    obj = object_fields(raw, path, "name arguments", "call_id")
    call_id = obj.get("call_id")
    return ToolCall(
        _text(obj["name"], f"{path}.name"),
        _dict(obj["arguments"], f"{path}.arguments"),
        None if call_id is None else _text(call_id, f"{path}.call_id"),
    )


def _response(raw: Any, path: str) -> ToolResponse:
    obj = object_fields(raw, path, "call_id name output", "error latency_ms")
    latency = obj.get("latency_ms")
    return ToolResponse(
        None if obj["call_id"] is None else _text(obj["call_id"], f"{path}.call_id"),
        _text(obj["name"], f"{path}.name"),
        obj["output"],
        _nullable_text(obj.get("error"), f"{path}.error"),
        None if latency is None else nonnegative_number(latency, f"{path}.latency_ms"),
    )


def _step(raw: Any, path: str) -> TraceStep:
    obj = object_fields(
        raw, path, "index role content tool_calls tool_responses latency_ms "
        "prompt_tokens completion_tokens cost_usd",
    )
    calls = _list(obj["tool_calls"], f"{path}.tool_calls")
    responses = _list(obj["tool_responses"], f"{path}.tool_responses")
    return TraceStep(
        nonnegative_int(obj["index"], f"{path}.index"),
        _text(obj["role"], f"{path}.role"),
        _nullable_text(obj["content"], f"{path}.content"),
        [_call(c, f"{path}.tool_calls[{i}]") for i, c in enumerate(calls)],
        [_response(r, f"{path}.tool_responses[{i}]") for i, r in enumerate(responses)],
        nonnegative_number(obj["latency_ms"], f"{path}.latency_ms"),
        nonnegative_int(obj["prompt_tokens"], f"{path}.prompt_tokens"),
        nonnegative_int(obj["completion_tokens"], f"{path}.completion_tokens"),
        nonnegative_number(obj["cost_usd"], f"{path}.cost_usd"),
    )


def validate_trace(raw: Any) -> Trace:
    """Validate a decoded JSON object and return its typed representation."""
    check_json_value(raw, "trace")
    obj = object_fields(raw, "trace", "trace_id task model steps outcome final_output metadata")
    steps = [
        _step(step, f"steps[{i}]") for i, step in enumerate(_list(obj["steps"], "steps"))
    ]
    for i in range(1, len(steps)):
        if steps[i].index <= steps[i - 1].index:
            raise ValidationError(f"steps[{i}].index: indices must be strictly increasing")
    trace = Trace(
        _text(obj["trace_id"], "trace_id"),
        _text(obj["task"], "task"),
        _nullable_text(obj["model"], "model"),
        steps,
        _text(obj["outcome"], "outcome"),
        _nullable_text(obj["final_output"], "final_output"),
        _dict(obj["metadata"], "metadata"),
    )
    trace.tool_exchanges()
    return trace


def iter_traces(lines: Iterable[str | bytes]) -> Iterator[Trace]:
    """Read JSONL incrementally. Diagnostics count physical lines from one."""
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        try:
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not line.strip():
                continue
            trace = validate_trace(decode_json(line))
            if trace.trace_id in seen:
                raise ValidationError(f"duplicate trace_id {trace.trace_id!r}")
        except (ValueError, RecursionError) as exc:
            raise ValidationError(f"line {number}: {exc}") from exc
        seen.add(trace.trace_id)
        yield trace


def load_traces(path: str | Path) -> list[Trace]:
    with Path(path).open("rb") as source:
        return list(iter_traces(source))


@contextmanager
def atomic_text_writer(path: str | Path) -> Generator[IO[str], None, None]:
    """Publish a UTF-8 file only once all content has been written."""
    destination = Path(path)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            yield stream.file
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def dump_traces(traces: Iterable[Trace], path: str | Path) -> None:
    """Atomically replace a JSONL file after validating the entire new run."""
    seen: set[str] = set()
    with atomic_text_writer(path) as stream:
        for number, trace in enumerate(traces, 1):
            try:
                record = validate_trace(asdict(trace))
                if trace.trace_id in seen:
                    raise ValidationError(f"duplicate trace_id {trace.trace_id!r}")
                seen.add(trace.trace_id)
                stream.write(json.dumps(asdict(record), sort_keys=True, separators=(",", ":")) + "\n")
            except (ValueError, TypeError, RecursionError) as exc:
                raise ValidationError(f"line {number}: {exc}") from exc
