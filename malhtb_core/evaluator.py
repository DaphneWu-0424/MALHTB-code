"""Evaluator interfaces for harness smoke tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from malhtb_core.schema import TraceRecord


@dataclass
class EvaluationResult:
    task_id: str
    passed: bool
    score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    raw: Any | None = None


class BaseEvaluator(ABC):
    """Abstract evaluator that benchmark adapters can delegate to."""

    @abstractmethod
    def evaluate(self, task_id: str, trace: TraceRecord, artifacts: dict[str, Any]) -> EvaluationResult:
        raise NotImplementedError


class SmokeEvaluator(BaseEvaluator):
    """Connectivity-only evaluator for non-harness plumbing tests.

    Harness adapters must NOT use this class; they must call benchmark official evaluators.
    """

    def evaluate(self, task_id: str, trace: TraceRecord, artifacts: dict[str, Any]) -> EvaluationResult:
        has_events = len(trace.events) > 0
        has_end = any(
            event.event in {"eval", "run_end", "evaluation"} for event in trace.events
        )
        passed = has_events and (has_end or artifacts.get("allow_partial", False))
        return EvaluationResult(
            task_id=task_id,
            passed=passed,
            score=1.0 if passed else 0.0,
            details={
                "event_count": len(trace.events),
                "has_end_event": has_end,
            },
        )
