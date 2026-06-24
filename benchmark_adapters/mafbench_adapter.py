"""MAFBench benchmark adapter (minimal wrapper)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmark_adapters.base import BenchmarkAdapter
from benchmark_adapters.official_eval import evaluate_mafbench
from benchmark_adapters.tools import build_tool_registry
from malhtb_core.evaluator import EvaluationResult
from malhtb_core.schema import BenchmarkRunConfig
from malhtb_core.tool_wrapper import ToolRegistry


class MAFBenchAdapter(BenchmarkAdapter):
    name = "mafbench"
    default_root = "mafbench"

    SMOKE_TASKS = ["single_agent/crew_csqa_smoke", "single_agent/direct_llm_smoke"]

    def __init__(
        self,
        malhtb_root: str | Path | None = None,
        benchmark_root: str | Path | None = None,
        config: BenchmarkRunConfig | None = None,
    ) -> None:
        super().__init__(malhtb_root, benchmark_root, config)
        self.repo_root = self.benchmark_root / "repos" / "MAFBench"

    def list_tasks(self, split: str, max_tasks: int) -> list[str]:
        if split == "smoke":
            tasks = list(self.SMOKE_TASKS)
        else:
            topology_dir = self.repo_root / "multi_agent" / "topology"
            tasks = list(self.SMOKE_TASKS)
            if topology_dir.is_dir():
                tasks = sorted(path.stem for path in topology_dir.glob("*.py") if path.name != "__init__.py")
        return tasks[:max_tasks] if max_tasks else tasks

    def load_task(self, task_id: str) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "benchmark": self.name,
            "repo_root": str(self.repo_root),
            "category": task_id.split("/", 1)[0] if "/" in task_id else "single_agent",
        }

    def get_tools(self, task: dict[str, Any]) -> ToolRegistry:
        from benchmark_adapters.runtime import mafbench as maf_runtime

        return build_tool_registry(
            [
                (
                    "mafbench_tool_invoke",
                    "MAFBench smoke task tool/data loader",
                    {
                        "type": "object",
                        "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}},
                        "required": ["tool_name"],
                    },
                    lambda tool_name, arguments=None, task=None, artifacts=None, run_config=None, **_: maf_runtime.tool_invoke(
                        task or {},
                        tool_name=tool_name,
                        arguments=arguments,
                        artifacts=artifacts,
                        run_config=run_config,
                    ),
                )
            ]
        )

    def evaluate(self, task: dict[str, Any], run_artifacts: dict[str, Any]) -> EvaluationResult:
        return evaluate_mafbench(task, run_artifacts)


MAFBenchBenchmarkAdapter = MAFBenchAdapter
