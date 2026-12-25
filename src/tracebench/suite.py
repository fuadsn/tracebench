"""Assertion-suite format and validation. Cases are keyed by stable trace ID."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from ._yaml import parse_yaml
from .io import (
    check_json_value,
    decode_json,
    nonnegative_int,
    nonnegative_number,
    object_fields,
)
from .schema import ValidationError


@dataclass(frozen=True)
class MockReply:
    output: Any = None
    error: str | None = None


Mode = Literal["exact", "subsequence", "required"]


@dataclass(frozen=True)
class SequenceRule:
    mode: Mode
    tools: list[str]


@dataclass(frozen=True)
class ArgumentRule:
    tool: str
    equals: dict[str, Any]
    required_keys: list[str]
    types: dict[str, str]
    regex: dict[str, str]


@dataclass(frozen=True)
class FuzzyRule:
    text: str
    min_ratio: float


@dataclass(frozen=True)
class OutputRule:
    contains: str | None = None
    regex: str | None = None
    fuzzy: FuzzyRule | None = None


@dataclass
class Rules:
    sequence: SequenceRule | None = None
    arguments: list[ArgumentRule] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    budgets: dict[str, float | int] = field(default_factory=dict)
    expected_outcome: str | None = None
    final_output: OutputRule | None = None
    responses: dict[str, MockReply] = field(default_factory=dict)


@dataclass
class Suite:
    name: str
    cases: dict[str, Rules]
    defaults: Rules = field(default_factory=Rules)
    mocks: dict[str, MockReply] = field(default_factory=dict)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{path}: expected nonempty string")
    return value


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(k, str) and k.strip() for k in value):
        raise ValidationError(f"{path}: expected mapping with nonempty string keys")
    return value


def _strings(value: Any, path: str) -> list[str]:
    if not isinstance(value, list):
        raise ValidationError(f"{path}: expected array of strings")
    return [_string(item, f"{path}[{i}]") for i, item in enumerate(value)]


def _pattern(value: Any, path: str) -> str:
    pattern = _string(value, path)
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValidationError(f"{path}: invalid regex: {exc}") from exc
    return pattern


def _replies(value: Any, path: str) -> dict[str, MockReply]:
    replies: dict[str, MockReply] = {}
    for name, raw in _mapping(value, path).items():
        entry = object_fields(raw, f"{path}.{name}", "", "output error")
        if len(entry) != 1:
            raise ValidationError(f"{path}.{name}: specify exactly one of output or error")
        error = _string(entry["error"], f"{path}.{name}.error") if "error" in entry else None
        replies[name] = MockReply(entry.get("output"), error)
    return replies


def _arguments(value: Any, path: str) -> ArgumentRule:
    obj = object_fields(value, path, "tool", "equals required_keys types regex")
    tool = _string(obj["tool"], f"{path}.tool")
    equals = _mapping(obj.get("equals", {}), f"{path}.equals")
    required = _strings(obj.get("required_keys", []), f"{path}.required_keys")
    types: dict[str, str] = {}
    for key, kind in _mapping(obj.get("types", {}), f"{path}.types").items():
        if kind not in ("string", "integer", "number", "boolean", "null", "object", "array"):
            raise ValidationError(f"{path}.types.{key}: unknown JSON type {kind!r}")
        types[key] = kind
    patterns = {
        key: _pattern(pattern, f"{path}.regex.{key}")
        for key, pattern in _mapping(obj.get("regex", {}), f"{path}.regex").items()
    }
    if not (equals or required or types or patterns):
        raise ValidationError(f"{path}: expected at least one argument check")
    return ArgumentRule(tool, equals, required, types, patterns)


def _output(value: Any, path: str) -> OutputRule:
    obj = object_fields(value, path, "", "contains regex fuzzy")
    if not obj:
        raise ValidationError(f"{path}: expected an output check")
    fuzzy = None
    if "fuzzy" in obj:
        f = object_fields(obj["fuzzy"], f"{path}.fuzzy", "text min_ratio")
        ratio = nonnegative_number(f["min_ratio"], f"{path}.fuzzy.min_ratio")
        if ratio > 1:
            raise ValidationError(f"{path}.fuzzy.min_ratio: expected a ratio from 0 to 1")
        fuzzy = FuzzyRule(_string(f["text"], f"{path}.fuzzy.text"), ratio)
    return OutputRule(
        _string(obj["contains"], f"{path}.contains") if "contains" in obj else None,
        _pattern(obj["regex"], f"{path}.regex") if "regex" in obj else None,
        fuzzy,
    )


def _rules(value: Any, path: str) -> Rules:
    obj = object_fields(
        value, path, "", "sequence arguments forbidden_tools budgets expected_outcome final_output responses"
    )
    sequence = None
    if "sequence" in obj:
        seq = object_fields(obj["sequence"], f"{path}.sequence", "mode tools")
        if seq["mode"] not in ("exact", "subsequence", "required"):
            raise ValidationError(f"{path}.sequence.mode: expected exact, subsequence, or required")
        sequence = SequenceRule(cast(Mode, seq["mode"]), _strings(seq["tools"], f"{path}.sequence.tools"))
    args = obj.get("arguments", [])
    if not isinstance(args, list):
        raise ValidationError(f"{path}.arguments: expected array")
    budgets = object_fields(obj.get("budgets", {}), f"{path}.budgets", "",
                            "max_steps max_latency_ms max_tokens max_cost_usd")
    limits: dict[str, float | int] = {}
    for key, amount in budgets.items():
        parse = nonnegative_int if key in ("max_steps", "max_tokens") else nonnegative_number
        limits[key] = parse(amount, f"{path}.budgets.{key}")
    return Rules(
        sequence,
        [_arguments(a, f"{path}.arguments[{i}]") for i, a in enumerate(args)],
        _strings(obj.get("forbidden_tools", []), f"{path}.forbidden_tools"),
        limits,
        _string(obj["expected_outcome"], f"{path}.expected_outcome") if "expected_outcome" in obj else None,
        _output(obj["final_output"], f"{path}.final_output") if "final_output" in obj else None,
        _replies(obj.get("responses", {}), f"{path}.responses"),
    )


def parse_suite(value: Any) -> Suite:
    """Compile a decoded JSON/YAML object, rejecting unknown rules early."""
    check_json_value(value, "suite")
    obj = object_fields(value, "suite", "cases", "name defaults mocks")
    cases = {key: _rules(rules, f"cases.{key}") for key, rules in _mapping(obj["cases"], "cases").items()}
    if not cases:
        raise ValidationError("cases: expected at least one trace ID")
    return Suite(
        _string(obj.get("name", "suite"), "name"),
        cases, _rules(obj.get("defaults", {}), "defaults"), _replies(obj.get("mocks", {}), "mocks"),
    )


def load_suite(path: str | Path) -> Suite:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
        if source.suffix.lower() == ".json":
            return parse_suite(decode_json(text))
        if source.suffix.lower() in (".yaml", ".yml"):
            return parse_suite(parse_yaml(text))
        raise ValidationError("expected a .json, .yaml, or .yml suite")
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"{source}: {exc}") from exc
