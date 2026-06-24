"""Shared MALHTB topology adapter for official harness repos (MALHTB matrix eval)."""

from __future__ import annotations

from typing import Any

from harnesses.base import HarnessAdapter
from harnesses.executor import execute_topology
from harnesses.runtime import ExecutionStats
from malhtb_core.logger import TraceLogger
from malhtb_core.tool_wrapper import ToolRegistry


class SharedTopologyAdapter(HarnessAdapter):
    """Runs MALHTB topologies under a named harness label (official repo is vendored separately)."""

    def __init__(self, name: str) -> None:
        self.name = name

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
        return execute_topology(
            framework=self.name,
            task=task,
            topology=topology,
            agents=agents,
            tools=tools,
            model_config=model_config,
            run_config=run_config,
            logger=logger,
            stats=stats,
        )
