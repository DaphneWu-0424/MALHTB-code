"""JSONL trace logger for multi-agent harness instrumentation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from malhtb_core.schema import TraceEvent, validate_trace_event_dict


def trace_run_dir(
    output_root: str | Path,
    benchmark: str,
    harness: str,
    topology: str,
    task_id: str,
    run_id: str,
) -> Path:
    safe_task_id = task_id.replace("/", "_")
    return Path(output_root) / benchmark / harness / topology / safe_task_id / run_id


@dataclass
class RunSummary:
    run_id: str
    benchmark: str
    task_id: str
    harness: str
    topology: str
    model: str
    success: bool | None
    score: float | None
    total_tokens: int
    communication_tokens: int
    tool_calls: int
    wall_time_sec: float
    trace_valid: bool
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "harness": self.harness,
            "topology": self.topology,
            "model": self.model,
            "success": self.success,
            "score": self.score,
            "total_tokens": self.total_tokens,
            "communication_tokens": self.communication_tokens,
            "tool_calls": self.tool_calls,
            "wall_time_sec": self.wall_time_sec,
            "trace_valid": self.trace_valid,
            "error": self.error,
        }


class TraceLogger:
    """Canonical trace writer shared by all harness adapters."""

    def __init__(
        self,
        output_root: str | Path,
        benchmark: str,
        harness: str,
        topology: str,
        task_id: str,
        run_id: str,
    ) -> None:
        self.output_root = Path(output_root)
        self.benchmark = benchmark
        self.harness = harness
        self.topology = topology
        self.task_id = task_id
        self.run_id = run_id
        self.run_dir = trace_run_dir(output_root, benchmark, harness, topology, task_id, run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.run_dir / "trace.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        self._events: list[TraceEvent] = []
        self._closed = False
        self._trace_valid = True
        self._total_tokens = 0
        self._communication_tokens = 0
        self._tool_calls = 0

        self._handle = self.trace_path.open("a", encoding="utf-8")

    def _emit(self, event: TraceEvent) -> None:
        if self._closed:
            raise RuntimeError("TraceLogger is closed")

        errors = event.validate()
        if errors:
            self._trace_valid = False
            raise ValueError(f"Invalid trace event ({event.event}): {', '.join(errors)}")

        record = event.to_dict()
        self._events.append(event)
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def log_task_start(
        self,
        *,
        benchmark: str,
        task_id: str,
        harness: str | None = None,
        topology: str | None = None,
        run_id: str | None = None,
        model: str | None = None,
        **extra: Any,
    ) -> None:
        self._emit(
            TraceEvent.task_start(
                benchmark=benchmark,
                task_id=task_id,
                harness=harness or self.harness,
                topology=topology or self.topology,
                run_id=run_id or self.run_id,
                model=model,
                **extra,
            )
        )

    def log_agent_message(
        self,
        *,
        from_agent: str,
        to_agent: str,
        content: str,
        tokens: int,
        **extra: Any,
    ) -> None:
        self._communication_tokens += int(tokens)
        self._emit(
            TraceEvent.agent_message(
                from_agent=from_agent,
                to_agent=to_agent,
                content=content,
                tokens=int(tokens),
                **extra,
            )
        )

    def log_model_call(
        self,
        *,
        agent: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_sec: float,
        **extra: Any,
    ) -> None:
        self._total_tokens += int(prompt_tokens) + int(completion_tokens)
        self._emit(
            TraceEvent.model_call(
                agent=agent,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                latency_sec=float(latency_sec),
                **extra,
            )
        )

    def log_tool_call(self, *, agent: str, tool: str, args: dict[str, Any], **extra: Any) -> None:
        self._tool_calls += 1
        self._emit(TraceEvent.tool_call(agent=agent, tool=tool, args=args, **extra))

    def log_tool_result(
        self,
        *,
        agent: str,
        tool: str,
        status: str,
        summary: str,
        **extra: Any,
    ) -> None:
        self._emit(
            TraceEvent.tool_result(
                agent=agent,
                tool=tool,
                status=status,
                summary=summary,
                **extra,
            )
        )

    def log_handoff(
        self,
        *,
        from_agent: str,
        to_agent: str,
        handoff_type: str,
        content: str,
        **extra: Any,
    ) -> None:
        self._emit(
            TraceEvent.handoff(
                from_agent=from_agent,
                to_agent=to_agent,
                handoff_type=handoff_type,
                content=content,
                **extra,
            )
        )

    def log_state_update(self, *, agent: str, key: str, value: Any, **extra: Any) -> None:
        self._emit(TraceEvent.state_update(agent=agent, key=key, value=value, **extra))

    def log_eval(
        self,
        *,
        success: bool | None,
        score: float | None,
        raw_result: dict[str, Any],
        **extra: Any,
    ) -> None:
        self._emit(
            TraceEvent.eval_event(
                success=success,
                score=score,
                raw_result=raw_result,
                **extra,
            )
        )

    def log_error(self, *, stage: str, agent: str, message: str, **extra: Any) -> None:
        self._emit(TraceEvent.error_event(stage=stage, agent=agent, message=message, **extra))

    def close(
        self,
        *,
        model: str,
        success: bool | None,
        score: float | None,
        wall_time_sec: float,
        error: str | None = None,
        total_tokens: int | None = None,
        communication_tokens: int | None = None,
        tool_calls: int | None = None,
    ) -> Path:
        if self._closed:
            return self.summary_path

        trace_valid = self._trace_valid and self._validate_trace_file()
        summary = RunSummary(
            run_id=self.run_id,
            benchmark=self.benchmark,
            task_id=self.task_id,
            harness=self.harness,
            topology=self.topology,
            model=model,
            success=success,
            score=score,
            total_tokens=total_tokens if total_tokens is not None else self._total_tokens,
            communication_tokens=(
                communication_tokens if communication_tokens is not None else self._communication_tokens
            ),
            tool_calls=tool_calls if tool_calls is not None else self._tool_calls,
            wall_time_sec=float(wall_time_sec),
            trace_valid=trace_valid,
            error=error,
        )

        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())

        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        return self.summary_path

    def _validate_trace_file(self) -> bool:
        if not self.trace_path.exists():
            return False
        try:
            for line in self.trace_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if validate_trace_event_dict(record):
                    return False
            return True
        except (OSError, json.JSONDecodeError):
            return False

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def communication_tokens(self) -> int:
        return self._communication_tokens

    @property
    def tool_calls(self) -> int:
        return self._tool_calls

    def __enter__(self) -> TraceLogger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._closed:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
            self._closed = True
