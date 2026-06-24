"""Unified data schemas for harness traces, topology, and run configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class AgentRole(str, Enum):
    """Fixed agent roles used across harness topologies."""

    PLANNER = "planner"
    EXECUTOR = "executor"
    CRITIC = "critic"
    SINGLE = "single"


class TraceEventType(str, Enum):
    """Canonical trace event types (one JSON object per JSONL line)."""

    TASK_START = "task_start"
    AGENT_MESSAGE = "agent_message"
    MODEL_CALL = "model_call"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    HANDOFF = "handoff"
    STATE_UPDATE = "state_update"
    EVAL = "eval"
    ERROR = "error"


TRACE_EVENT_TYPES = {item.value for item in TraceEventType}

# Required fields per event type (excluding universal "event" and "timestamp").
EVENT_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    TraceEventType.TASK_START.value: ("benchmark", "task_id"),
    TraceEventType.AGENT_MESSAGE.value: ("from", "to", "content", "tokens"),
    TraceEventType.MODEL_CALL.value: ("agent", "prompt_tokens", "completion_tokens", "latency_sec"),
    TraceEventType.TOOL_CALL.value: ("agent", "tool", "args"),
    TraceEventType.TOOL_RESULT.value: ("agent", "tool", "status", "summary"),
    TraceEventType.HANDOFF.value: ("from", "to", "handoff_type", "content"),
    TraceEventType.STATE_UPDATE.value: ("agent", "key", "value"),
    TraceEventType.EVAL.value: ("success", "score", "raw_result"),
    TraceEventType.ERROR.value: ("stage", "agent", "message"),
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TraceEvent:
    """Single JSONL trace record with flat top-level fields."""

    record: dict[str, Any]

    @property
    def event(self) -> str:
        return str(self.record["event"])

    @property
    def timestamp(self) -> str:
        return str(self.record["timestamp"])

    def to_dict(self) -> dict[str, Any]:
        return dict(self.record)

    @classmethod
    def create(cls, event: str | TraceEventType, **fields: Any) -> TraceEvent:
        event_name = event.value if isinstance(event, TraceEventType) else str(event)
        record: dict[str, Any] = {
            "event": event_name,
            "timestamp": fields.pop("timestamp", utc_timestamp()),
        }
        record.update(fields)
        return cls(record)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceEvent:
        return cls(dict(data))

    @classmethod
    def task_start(
        cls,
        *,
        benchmark: str,
        task_id: str,
        harness: str | None = None,
        topology: str | None = None,
        run_id: str | None = None,
        model: str | None = None,
        **extra: Any,
    ) -> TraceEvent:
        payload = {"benchmark": benchmark, "task_id": task_id, **extra}
        if harness is not None:
            payload["harness"] = harness
        if topology is not None:
            payload["topology"] = topology
        if run_id is not None:
            payload["run_id"] = run_id
        if model is not None:
            payload["model"] = model
        return cls.create(TraceEventType.TASK_START, **payload)

    @classmethod
    def agent_message(
        cls,
        *,
        from_agent: str,
        to_agent: str,
        content: str,
        tokens: int,
        **extra: Any,
    ) -> TraceEvent:
        return cls.create(
            TraceEventType.AGENT_MESSAGE,
            **{"from": from_agent, "to": to_agent, "content": content, "tokens": tokens, **extra},
        )

    @classmethod
    def model_call(
        cls,
        *,
        agent: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_sec: float,
        **extra: Any,
    ) -> TraceEvent:
        return cls.create(
            TraceEventType.MODEL_CALL,
            agent=agent,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=latency_sec,
            **extra,
        )

    @classmethod
    def tool_call(cls, *, agent: str, tool: str, args: dict[str, Any], **extra: Any) -> TraceEvent:
        return cls.create(TraceEventType.TOOL_CALL, agent=agent, tool=tool, args=args, **extra)

    @classmethod
    def tool_result(
        cls,
        *,
        agent: str,
        tool: str,
        status: str,
        summary: str,
        **extra: Any,
    ) -> TraceEvent:
        return cls.create(
            TraceEventType.TOOL_RESULT,
            agent=agent,
            tool=tool,
            status=status,
            summary=summary,
            **extra,
        )

    @classmethod
    def handoff(
        cls,
        *,
        from_agent: str,
        to_agent: str,
        handoff_type: str,
        content: str,
        **extra: Any,
    ) -> TraceEvent:
        return cls.create(
            TraceEventType.HANDOFF,
            **{"from": from_agent, "to": to_agent, "handoff_type": handoff_type, "content": content, **extra},
        )

    @classmethod
    def state_update(cls, *, agent: str, key: str, value: Any, **extra: Any) -> TraceEvent:
        return cls.create(TraceEventType.STATE_UPDATE, agent=agent, key=key, value=value, **extra)

    @classmethod
    def eval_event(
        cls,
        *,
        success: bool | None,
        score: float | None,
        raw_result: dict[str, Any],
        **extra: Any,
    ) -> TraceEvent:
        return cls.create(
            TraceEventType.EVAL,
            success=success,
            score=score,
            raw_result=raw_result,
            **extra,
        )

    @classmethod
    def error_event(cls, *, stage: str, agent: str, message: str, **extra: Any) -> TraceEvent:
        return cls.create(TraceEventType.ERROR, stage=stage, agent=agent, message=message, **extra)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if "event" not in self.record:
            errors.append("missing event")
        elif self.record["event"] not in TRACE_EVENT_TYPES:
            errors.append(f"unknown event: {self.record['event']}")
        if "timestamp" not in self.record or not self.record["timestamp"]:
            errors.append("missing timestamp")

        required = EVENT_REQUIRED_FIELDS.get(self.event, ())
        for key in required:
            if key not in self.record:
                errors.append(f"missing required field: {key}")
        return errors


@dataclass
class TraceRecord:
    """In-memory trace bundle for one harness run."""

    run_id: str
    harness: str
    benchmark: str
    task_id: str
    topology: str
    model: str
    events: list[TraceEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "harness": self.harness,
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "topology": self.topology,
            "model": self.model,
            "events": [event.to_dict() for event in self.events],
            "metadata": self.metadata,
        }


@dataclass
class AgentMessage:
    role: str
    content: str
    agent_id: str | None = None
    agent_role: AgentRole | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    tool_name: str
    arguments: dict[str, Any]
    result: Any | None = None
    agent_id: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HarnessRunConfig:
    """Fixed harness-level configuration for reproducible smoke tests."""

    harness: str
    topology: str
    model_config: str
    prompt_version: str = "v1"
    seed: int | None = None
    max_steps: int = 50
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRunConfig:
    """Benchmark-specific run configuration."""

    benchmark: str
    task_ids: list[str] = field(default_factory=list)
    split: str = "smoke"
    max_tasks: int = 1
    benchmark_root: str | None = None
    evaluator: str = "official"
    extra: dict[str, Any] = field(default_factory=dict)


def validate_trace_event_dict(record: dict[str, Any]) -> list[str]:
    return TraceEvent.from_dict(record).validate()


def load_trace_jsonl(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events
