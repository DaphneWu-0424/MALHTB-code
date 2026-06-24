"""HarnessAudit adapter — runs ECC deterministic repo audit script."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from harnesses.base import HarnessAdapter
from harnesses.repo_registry import repo_path
from harnesses.runtime import ExecutionStats
from malhtb_core.logger import TraceLogger
from malhtb_core.tool_wrapper import ToolRegistry


class HarnessAuditAdapter(HarnessAdapter):
    name = "harness-audit"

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
        audit_root = str(run_config.get("audit_root", task.get("audit_root", ".")))
        scope = str(task.get("scope", run_config.get("audit_scope", "repo")))
        ecc_root = repo_path(self.name)
        script = ecc_root / "scripts" / "harness-audit.js"
        if not script.is_file():
            raise FileNotFoundError(f"HarnessAudit script not found: {script}")

        proc = subprocess.run(
            ["node", str(script), scope, "--format", "json", "--root", audit_root],
            cwd=str(ecc_root),
            capture_output=True,
            text=True,
            check=False,
            env={"AUDIT_ROOT": audit_root, **dict(**__import__("os").environ)},
        )
        stdout = proc.stdout.strip()
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"harness-audit failed ({proc.returncode})")

        audit = json.loads(stdout)
        logger.log_state_update(agent="system", key="harness_audit", value=audit)
        return {
            "framework": self.name,
            "task_id": str(task.get("task_id", "audit")),
            "final_answer": json.dumps(audit, ensure_ascii=False),
            "audit_result": audit,
            "overall_score": audit.get("overall_score"),
        }
