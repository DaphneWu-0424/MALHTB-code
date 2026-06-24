"""MultiAgentBench / MARBLE benchmark adapter (minimal wrapper)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from benchmark_adapters.base import BenchmarkAdapter
from benchmark_adapters.official_eval import evaluate_multiagentbench
from benchmark_adapters.tools import build_tool_registry
from malhtb_core.evaluator import EvaluationResult
from malhtb_core.schema import BenchmarkRunConfig
from malhtb_core.tool_wrapper import ToolRegistry


class MultiAgentBenchAdapter(BenchmarkAdapter):
    name = "multiagentbench"
    default_root = "multiagentbench"

    SMOKE_SCENARIO = "database"
    SMOKE_TASKS = ["task_1", "task_2"]

    def __init__(
        self,
        malhtb_root: str | Path | None = None,
        benchmark_root: str | Path | None = None,
        config: BenchmarkRunConfig | None = None,
    ) -> None:
        super().__init__(malhtb_root, benchmark_root, config)
        self.configs_root = self.benchmark_root / "configs_generated"

    def list_tasks(self, split: str, max_tasks: int) -> list[str]:
        scenario = self.config.extra.get("scenario", self.SMOKE_SCENARIO)
        if split == "smoke":
            tasks = [f"{scenario}/{name}" for name in self.SMOKE_TASKS]
        else:
            scenario_dir = self.configs_root / scenario
            if scenario_dir.is_dir():
                tasks = [f"{scenario}/{path.stem}" for path in sorted(scenario_dir.glob("task_*.yaml"))]
            else:
                tasks = [f"{scenario}/{self.SMOKE_TASKS[0]}"]
        return tasks[:max_tasks] if max_tasks else tasks

    def load_task(self, task_id: str) -> dict[str, Any]:
        if "/" in task_id:
            scenario, stem = task_id.split("/", 1)
        else:
            scenario = self.config.extra.get("scenario", self.SMOKE_SCENARIO)
            stem = task_id
        config_path = self.configs_root / scenario / f"{stem}.yaml"
        payload: dict[str, Any] = {
            "task_id": task_id,
            "benchmark": self.name,
            "scenario": scenario,
            "config_path": str(config_path),
        }
        if config_path.is_file():
            payload["config"] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return payload

    def get_tools(self, task: dict[str, Any]) -> ToolRegistry:
        from benchmark_adapters.runtime import multiagentbench as marble_runtime

        return build_tool_registry(
            [
                (
                    "marble_agent_step",
                    "MultiAgentBench config-driven coordination step",
                    {
                        "type": "object",
                        "properties": {"message": {"type": "string"}},
                        "required": ["message"],
                    },
                    lambda message, task=None, artifacts=None, run_config=None, **_: marble_runtime.agent_step(
                        task or {},
                        message=message,
                        artifacts=artifacts,
                        run_config=run_config,
                    ),
                )
            ]
        )

    def evaluate(self, task: dict[str, Any], run_artifacts: dict[str, Any]) -> EvaluationResult:
        return evaluate_multiagentbench(task, run_artifacts)
