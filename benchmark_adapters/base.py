"""Base benchmark adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

from malhtb_core.evaluator import EvaluationResult
from malhtb_core.schema import BenchmarkRunConfig
from malhtb_core.tool_wrapper import ToolRegistry


class BenchmarkAdapter(ABC):
    """Unified benchmark adapter interface for harness smoke tests."""

    name: str
    default_root: str

    def __init__(
        self,
        malhtb_root: str | Path | None = None,
        benchmark_root: str | Path | None = None,
        config: BenchmarkRunConfig | None = None,
    ) -> None:
        self.malhtb_root = Path(malhtb_root or Path(__file__).resolve().parents[1])
        self.config = config or BenchmarkRunConfig(benchmark=self.name)
        self.benchmark_root = Path(
            benchmark_root or self.config.benchmark_root or self.malhtb_root / self.default_root
        )

    @abstractmethod
    def list_tasks(self, split: str, max_tasks: int) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def load_task(self, task_id: str) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_tools(self, task: dict[str, Any]) -> ToolRegistry:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, task: dict[str, Any], run_artifacts: dict[str, Any]) -> EvaluationResult:
        raise NotImplementedError

    def iter_tasks(
        self,
        split: str | None = None,
        max_tasks: int | None = None,
        task_ids: list[str] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        resolved_split = split or self.config.split
        resolved_max = max_tasks if max_tasks is not None else self.config.max_tasks
        tasks = task_ids or self.config.task_ids or self.list_tasks(resolved_split, resolved_max)
        if resolved_max:
            tasks = tasks[: resolved_max]
        for task_id in tasks:
            yield task_id, self.load_task(task_id)

    def describe(self) -> dict[str, Any]:
        return {
            "benchmark": self.name,
            "benchmark_root": str(self.benchmark_root),
            "split": self.config.split,
            "evaluator": self.config.evaluator,
        }

    def as_evaluator(self):
        """Return callable for HarnessAdapter.run_config['benchmark_evaluator']."""
        return self.evaluate


# Backward-compatible alias used by earlier scaffold code.
BaseBenchmarkAdapter = BenchmarkAdapter
