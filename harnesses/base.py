"""Base harness adapter interface."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from malhtb_core.evaluator import EvaluationResult
from malhtb_core.logger import TraceLogger
from malhtb_core.tool_wrapper import ToolRegistry
from harnesses.runtime import ExecutionStats


@dataclass
class HarnessRunResult:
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
    trace_path: str
    summary_path: str
    trace_valid: bool
    error: str | None


BenchmarkEvaluatorFn = Callable[[dict[str, Any], dict[str, Any]], EvaluationResult]


def _milestone_completion_rate(evaluation: EvaluationResult) -> float | None:
    """Derive milestone completion from official evaluator stages when available."""
    raw = evaluation.raw
    if not isinstance(raw, dict):
        return None
    stages = raw.get("stages")
    if not isinstance(stages, list) or not stages:
        return None
    passed = sum(1 for stage in stages if isinstance(stage, dict) and stage.get("success"))
    return round(passed / len(stages), 4)


class HarnessAdapter(ABC):
    """Unified harness interface; concrete adapters only implement _execute()."""

    name: str

    def run(
        self,
        task: dict[str, Any],
        topology: dict[str, Any],
        agents: list[dict[str, Any]],
        tools: ToolRegistry,
        model_config: dict[str, Any],
        run_config: dict[str, Any],
    ) -> HarnessRunResult:
        run_id = str(run_config["run_id"])
        output_root = Path(str(run_config.get("output_root", run_config.get("output_dir", "."))))
        benchmark = str(run_config.get("benchmark", task.get("benchmark", "unknown")))
        task_id = str(task.get("task_id", "unknown"))
        topology_name = str(topology.get("name", run_config.get("topology", "unknown")))
        model_name = str(model_config.get("model_name", model_config.get("model", "unknown")))
        benchmark_evaluator: BenchmarkEvaluatorFn = run_config["benchmark_evaluator"]

        logger = TraceLogger(
            output_root=output_root,
            benchmark=benchmark,
            harness=self.name,
            topology=topology_name,
            task_id=task_id,
            run_id=run_id,
        )
        stats = ExecutionStats()
        started = time.perf_counter()
        run_error: str | None = None
        artifacts: dict[str, Any] = {}

        logger.log_task_start(
            benchmark=benchmark,
            task_id=task_id,
            harness=self.name,
            topology=topology_name,
            run_id=run_id,
            model=model_name,
        )

        try:
            artifacts = self._execute(
                task=task,
                topology=topology,
                agents=agents,
                tools=tools,
                model_config=model_config,
                run_config=run_config,
                logger=logger,
                stats=stats,
            )
        except Exception as exc:
            run_error = str(exc)
            stats.error = run_error
            logger.log_error(stage="execute", agent="system", message=run_error)

        evaluation = benchmark_evaluator(task, artifacts)
        milestone_rate = _milestone_completion_rate(evaluation)
        if milestone_rate is not None:
            logger.log_state_update(
                agent="system",
                key="milestone_completion",
                value={"rate": milestone_rate, "source": "official_evaluator"},
            )
        logger.log_eval(
            success=evaluation.passed,
            score=evaluation.score,
            raw_result={
                "source": "official_benchmark_evaluator",
                "details": evaluation.details,
                "raw": evaluation.raw,
            },
        )

        wall_time_sec = round(time.perf_counter() - started, 4)
        summary_path = logger.close(
            model=model_name,
            success=evaluation.passed,
            score=evaluation.score,
            wall_time_sec=wall_time_sec,
            error=run_error or stats.error,
            total_tokens=stats.total_tokens,
            communication_tokens=stats.communication_tokens,
            tool_calls=stats.tool_calls,
        )

        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_data.update(
            {
                "budget_profile": stats.budget_profile,
                "setting_id": run_config.get("setting_id"),
                "budget_exhausted": stats.budget_exhausted,
                "model_turns": stats.model_turns,
                "milestone_completion_rate": milestone_rate,
            }
        )
        summary_path.write_text(json.dumps(summary_data, ensure_ascii=False, indent=2), encoding="utf-8")

        return HarnessRunResult(
            run_id=run_id,
            benchmark=benchmark,
            task_id=task_id,
            harness=self.name,
            topology=topology_name,
            model=model_name,
            success=evaluation.passed,
            score=evaluation.score,
            total_tokens=stats.total_tokens,
            communication_tokens=stats.communication_tokens,
            tool_calls=stats.tool_calls,
            wall_time_sec=wall_time_sec,
            trace_path=str(logger.trace_path),
            summary_path=str(summary_path),
            trace_valid=bool(summary_data.get("trace_valid")),
            error=run_error or stats.error,
        )

    @abstractmethod
    def _execute(
        self,
        *,
        task: dict[str, Any],
        topology: dict[str, Any],
        agents: list[dict[str, Any]],
        tools: ToolRegistry,
        model_config: dict[str, Any],
        run_config: dict[str, Any],
        logger: TraceLogger,
        stats: ExecutionStats,
    ) -> dict[str, Any]:
        """Framework-specific execution; must return artifacts for official evaluator."""
        raise NotImplementedError
