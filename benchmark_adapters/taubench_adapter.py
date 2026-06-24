"""Tau-Bench benchmark adapter (minimal wrapper)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmark_adapters.base import BenchmarkAdapter
from benchmark_adapters.official_eval import evaluate_taubench
from benchmark_adapters.tools import build_tool_registry
from malhtb_core.evaluator import EvaluationResult
from malhtb_core.schema import BenchmarkRunConfig
from malhtb_core.tool_wrapper import ToolRegistry


class TauBenchAdapter(BenchmarkAdapter):
    name = "taubench"
    default_root = "taubench"

    SMOKE_TASKS = ["tau3_smoke_0", "tau3_smoke_1"]

    def __init__(
        self,
        malhtb_root: str | Path | None = None,
        benchmark_root: str | Path | None = None,
        config: BenchmarkRunConfig | None = None,
    ) -> None:
        super().__init__(malhtb_root, benchmark_root, config)
        self.repo_root = self.benchmark_root / "repos" / "tau2-bench"

    def list_tasks(self, split: str, max_tasks: int) -> list[str]:
        if split == "smoke":
            tasks = list(self.SMOKE_TASKS)
        else:
            manifest = self.repo_root / "data" / "task_manifest.json"
            tasks = list(self.SMOKE_TASKS)
            if manifest.is_file():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                tasks = list(data.get("tasks", tasks))
        return tasks[:max_tasks] if max_tasks else tasks

    def load_task(self, task_id: str) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "benchmark": self.name,
            "suite": self.config.extra.get("suite", "tau3"),
            "repo_root": str(self.repo_root),
        }

    def get_tools(self, task: dict[str, Any]) -> ToolRegistry:
        from benchmark_adapters.runtime import taubench as tau_runtime

        return build_tool_registry(
            [
                (
                    "taubench_env_step",
                    "Tau-Bench environment step via tau2-bench run_task",
                    {
                        "type": "object",
                        "properties": {"action": {"type": "string"}},
                        "required": ["action"],
                    },
                    lambda action, task=None, artifacts=None, run_config=None, **_: _tau_env_step(
                        task or {}, action, artifacts, run_config
                    ),
                )
            ]
        )

    def evaluate(self, task: dict[str, Any], run_artifacts: dict[str, Any]) -> EvaluationResult:
        return evaluate_taubench(task, run_artifacts)


def _tau_env_step(
    task: dict[str, Any],
    action: str,
    artifacts: dict[str, Any] | None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from benchmark_adapters.runtime import taubench as tau_runtime

    return tau_runtime.env_step(task, action, artifacts=artifacts, run_config=run_config)


TauBenchBenchmarkAdapter = TauBenchAdapter
