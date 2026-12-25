"""A single-document YAML subset for suites: block and inline maps/lists."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .schema import ValidationError


@dataclass(frozen=True)
class _Line:
    number: int
    indent: int
    text: str


def _marks(text: str) -> Iterator[tuple[int, str, int]]:
    """Find delimiters outside quotes, with their flow-collection depth."""
    depth = 0
    quote = ""
    i = 0
    while i < len(text):
        char = text[i]
        if quote:
            if quote == '"' and char == "\\":
                i += 1
            elif char == quote:
                if quote == "'" and text[i + 1:i + 2] == "'":
                    i += 1
                else:
                    quote = ""
        elif char in "\"'" and (i == 0 or text[i - 1] in " \t[{,:-"):
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char in ",:#":
            yield i, char, depth
        i += 1


def _lines(source: str) -> list[_Line]:
    lines: list[_Line] = []
    for number, raw in enumerate(source.splitlines(), 1):
        for i, mark, _ in _marks(raw):
            if mark == "#" and (i == 0 or raw[i - 1].isspace()):
                raw = raw[:i]
                break
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        text = raw[indent:].rstrip()
        if text.startswith("\t"):
            raise ValidationError(f"line {number}: tabs in indentation")
        if not lines and text == "---" and indent == 0:
            continue
        # Give an inline list item its natural child column. This lets the
        # same block parser handle both '- tool: read' and a map below '-'.
        while text.startswith("- "):
            lines.append(_Line(number, indent, "-"))
            child = text[1:].lstrip(" ")
            indent += len(text) - len(child)
            text = child
        lines.append(_Line(number, indent, text))
    return lines


def _pair(text: str, *, flow: bool = False) -> tuple[str, str] | None:
    for i, mark, depth in _marks(text):
        if mark == ":" and depth == 0:
            if flow or i + 1 == len(text) or text[i + 1].isspace():
                return text[:i].strip(), text[i + 1:].strip()
    return None


def _key(text: str) -> str:
    key = _scalar(text)
    if not isinstance(key, str) or not key.strip():
        raise ValidationError("expected a nonempty string key")
    return key


def _insert(mapping: dict[str, Any], key: str, value: Any) -> None:
    if key in mapping:
        raise ValidationError(f"duplicate key {key!r}")
    mapping[key] = value


def _flow(text: str) -> dict[str, Any] | list[Any]:
    is_map = text[0] == "{"
    if text[-1] != ("}" if is_map else "]"):
        raise ValidationError("unterminated inline collection")
    inner = text[1:-1].strip()
    items: list[str] = []
    if inner:
        start = 0
        for i, mark, depth in _marks(inner):
            if mark == "," and depth == 0:
                items.append(inner[start:i].strip())
                start = i + 1
        items.append(inner[start:].strip())
    if not is_map:
        return [_scalar(item) for item in items]
    mapping: dict[str, Any] = {}
    for item in items:
        pair = _pair(item, flow=True)
        if pair is None:
            raise ValidationError("expected key: value in inline mapping")
        _insert(mapping, _key(pair[0]), _scalar(pair[1]))
    return mapping


def _scalar(text: str) -> Any:
    if not text:
        raise ValidationError("expected a value")
    if text[0] in "[{":
        return _flow(text)
    if text[0] == '"':
        return json.loads(text)
    if text[0] == "'":
        if not re.fullmatch("'(?:[^']|'')*'", text):
            raise ValidationError("invalid single-quoted string")
        return text[1:-1].replace("''", "'")
    if text in ("null", "~"):
        return None
    if text in ("true", "false"):
        return text == "true"
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", text):
        if "." not in text and "e" not in text.lower():
            return int(text)
        number = float(text)
        if not math.isfinite(number):
            raise ValidationError("expected finite number")
        return number
    if text[0] in "!&*|>%@\x60" or text == "<<":
        raise ValidationError(f"unsupported YAML syntax {text!r}")
    return text


class _Parser:
    def __init__(self, rows: list[_Line]) -> None:
        self.rows = rows
        self.pos = 0

    def _child(self, parent: int) -> Any:
        if self.pos < len(self.rows) and self.rows[self.pos].indent > parent:
            return self.block()
        return None

    def block(self) -> Any:
        row = self.rows[self.pos]
        indent = row.indent
        sequence = row.text == "-"
        items: list[Any] = []
        mapping: dict[str, Any] = {}
        while self.pos < len(self.rows) and self.rows[self.pos].indent == indent:
            row = self.rows[self.pos]
            self.pos += 1
            try:
                if sequence:
                    if row.text != "-":
                        raise ValidationError("expected a sequence item")
                    items.append(self._child(indent))
                else:
                    pair = _pair(row.text)
                    if pair is None:
                        if mapping or row.text == "-":
                            raise ValidationError("expected a mapping entry")
                        return _scalar(row.text)
                    key, tail = pair
                    _insert(mapping, _key(key), _scalar(tail) if tail else self._child(indent))
            except (ValueError, RecursionError) as exc:
                if isinstance(exc, ValidationError) and str(exc).startswith("line "):
                    raise
                raise ValidationError(f"line {row.number}: {exc}") from exc
        return items if sequence else mapping


def parse_yaml(source: str) -> Any:
    rows = _lines(source)
    if not rows:
        raise ValidationError("line 1: empty YAML document")
    if rows[0].indent:
        raise ValidationError(f"line {rows[0].number}: unexpected indentation")
    parser = _Parser(rows)
    result = parser.block()
    if parser.pos != len(rows):
        raise ValidationError(f"line {rows[parser.pos].number}: unexpected indentation or value")
    return result
