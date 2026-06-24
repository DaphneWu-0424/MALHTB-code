"""AppWorld benchmark adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmark_adapters.appworld_bridge import (
    DEFAULT_SMOKE_SPLIT,
    DEFAULT_SMOKE_TASKS,
    build_appworld_tools,
    evaluate_appworld_official,
    read_dataset_task_ids,
)
from benchmark_adapters.base import BenchmarkAdapter
from malhtb_core.evaluator import EvaluationResult
from malhtb_core.schema import BenchmarkRunConfig
from malhtb_core.tool_wrapper import ToolRegistry


class AppWorldAdapter(BenchmarkAdapter):
    name = "appworld"
    default_root = "appworld"

    def __init__(
        self,
        malhtb_root: str | Path | None = None,
        benchmark_root: str | Path | None = None,
        config: BenchmarkRunConfig | None = None,
    ) -> None:
        super().__init__(malhtb_root, benchmark_root, config)
        self.appworld_root = self.benchmark_root / "appworld_root"
        self.tasks_root = self.appworld_root / "data" / "tasks"
        self.datasets_root = self.appworld_root / "data" / "datasets"

    def list_tasks(self, split: str, max_tasks: int) -> list[str]:
        if split == "smoke":
            tasks = list(DEFAULT_SMOKE_TASKS)
        elif split == "step3":
            tasks = read_dataset_task_ids(self.datasets_root, "dev")
            if not tasks:
                tasks = read_dataset_task_ids(self.datasets_root, DEFAULT_SMOKE_SPLIT)
        else:
            tasks = read_dataset_task_ids(self.datasets_root, split)
            if not tasks:
                tasks = read_dataset_task_ids(self.datasets_root, DEFAULT_SMOKE_SPLIT)
        if max_tasks:
            tasks = tasks[:max_tasks]
        return tasks

    def load_task(self, task_id: str) -> dict[str, Any]:
        task_dir = self.tasks_root / task_id
        specs_path = task_dir / "specs.json"
        payload: dict[str, Any] = {
            "task_id": task_id,
            "benchmark": self.name,
            "split": self.config.split if self.config.split != "smoke" else DEFAULT_SMOKE_SPLIT,
            "task_dir": str(task_dir),
            "appworld_root": str(self.appworld_root),
            "appworld_project_root": str(self.benchmark_root),
        }
        if specs_path.is_file():
            specs = json.loads(specs_path.read_text(encoding="utf-8"))
            payload["specs"] = specs
            payload["instruction"] = specs.get("instruction")
            payload["prompt"] = specs.get("instruction")
        return payload

    def get_tools(self, task: dict[str, Any]) -> ToolRegistry:
        return build_appworld_tools(task)

    def evaluate(self, task: dict[str, Any], run_artifacts: dict[str, Any]) -> EvaluationResult:
        return evaluate_appworld_official(
            task,
            run_artifacts,
            appworld_project_root=self.benchmark_root,
            appworld_root=self.appworld_root,
        )


# Backward-compatible alias
AppWorldBenchmarkAdapter = AppWorldAdapter
