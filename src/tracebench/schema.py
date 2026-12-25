"""Canonical records. Step latency includes tool time and is counted once."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import fsum
from typing import Any


class ValidationError(ValueError):
    """A trace or suite violates its input contract."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass
class ToolResponse:
    call_id: str | None
    name: str
    output: Any
    error: str | None = None
    latency_ms: float | None = None


@dataclass
class TraceStep:
    index: int
    role: str
    content: str | None
    tool_calls: list[ToolCall]
    tool_responses: list[ToolResponse]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass
class Trace:
    trace_id: str
    task: str
    model: str | None
    steps: list[TraceStep]
    outcome: str
    final_output: str | None
    metadata: dict[str, Any]

    @property
    def total_latency_ms(self) -> float:
        return fsum(step.latency_ms for step in self.steps)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(step.prompt_tokens for step in self.steps)

    @property
    def total_completion_tokens(self) -> int:
        return sum(step.completion_tokens for step in self.steps)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return fsum(step.cost_usd for step in self.steps)

    @property
    def tool_call_names(self) -> list[str]:
        return [call.name for step in self.steps for call in step.tool_calls]

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def tool_exchanges(self) -> list[tuple[ToolCall, ToolResponse | None]]:
        """Pair in call order, even when named responses arrive out of order."""
        calls: list[ToolCall] = []
        responses: dict[int, ToolResponse] = {}
        ids: dict[str, int] = {}
        pending: dict[str, deque[int]] = defaultdict(deque)
        for i, step in enumerate(self.steps):
            for j, call in enumerate(step.tool_calls):
                slot = len(calls)
                if call.call_id is not None:
                    if call.call_id in ids:
                        raise ValidationError(
                            f"steps[{i}].tool_calls[{j}]: duplicate call_id {call.call_id!r}"
                        )
                    ids[call.call_id] = slot
                pending[call.name].append(slot)
                calls.append(call)

            for j, response in enumerate(step.tool_responses):
                path = f"steps[{i}].tool_responses[{j}]"
                if response.call_id is None:
                    queue = pending[response.name]
                    while queue and queue[0] in responses:
                        queue.popleft()
                    if not queue:
                        raise ValidationError(f"{path}: no pending call named {response.name!r}")
                    slot = queue.popleft()
                else:
                    if response.call_id not in ids:
                        raise ValidationError(f"{path}: unknown call_id {response.call_id!r}")
                    slot = ids[response.call_id]
                    if slot in responses:
                        raise ValidationError(f"{path}: duplicate response for {response.call_id!r}")
                    if calls[slot].name != response.name:
                        raise ValidationError(f"{path}.name: expected {calls[slot].name!r}")
                responses[slot] = response
        return [(call, responses.get(i)) for i, call in enumerate(calls)]
