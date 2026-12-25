from __future__ import annotations

import pytest

from tracebench import ToolCall, ToolResponse, Trace, TraceStep


@pytest.fixture
def sample() -> Trace:
    return Trace(
        "lookup", "Locate the parser.", "local-agent",
        [
            TraceStep(
                0, "assistant", None,
                [ToolCall("search_code", {"query": "parse", "limit": 2}, "s")],
                [], 8.25, 11, 4, 0.001,
            ),
            TraceStep(
                1, "assistant", "Open the match.",
                [ToolCall("read_file", {"path": "src/parse.py"}, "r")],
                [ToolResponse("s", "search_code", ["src/parse.py"], latency_ms=2)],
                12, 15, 3, 0.002,
            ),
            TraceStep(
                2, "assistant", "Found it.", [],
                [ToolResponse("r", "read_file", {"text": "def parse(s): ..."})],
                1.75, 20, 5, 0.003,
            ),
        ], "success", "Parser found in src/parse.py.", {"revision": "α"},
    )
