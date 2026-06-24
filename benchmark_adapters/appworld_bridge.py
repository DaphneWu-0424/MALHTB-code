"""AppWorld official bridge (read-only; does not modify upstream benchmark code)."""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path
from typing import Any

from malhtb_core.evaluator import EvaluationResult

DEFAULT_SMOKE_TASKS = ["09b0ee6_1", "166f4ff_1"]
DEFAULT_SMOKE_SPLIT = "test_normal"
DEFAULT_EXPERIMENT_NAME = "simplified_react_code_agent/alibaba/qwen3-4b-thinking-2507/test_normal"
DEFAULT_CONDA_ENV = "malhtb-appworld"


def read_dataset_task_ids(datasets_root: Path, split: str) -> list[str]:
    dataset_file = datasets_root / f"{split}.txt"
    if not dataset_file.is_file():
        return []
    return [
        line.strip()
        for line in dataset_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def task_output_dbs_path(
    appworld_root: Path,
    experiment_name: str,
    task_id: str,
) -> Path:
    return (
        appworld_root
        / "experiments"
        / "outputs"
        / experiment_name
        / "tasks"
        / task_id
        / "dbs"
    )


def resolve_experiment_name(task: dict[str, Any], run_artifacts: dict[str, Any]) -> str:
    return str(
        run_artifacts.get("experiment_name")
        or task.get("experiment_name")
        or DEFAULT_EXPERIMENT_NAME
    )


def invoke_official_evaluate_task(
    *,
    task_id: str,
    appworld_project_root: Path,
    appworld_root: Path,
    experiment_name: str,
    conda_env: str = DEFAULT_CONDA_ENV,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Call AppWorld official evaluate_task in the dedicated conda env."""
    conda_python = Path(os.environ.get("CONDA_BASE", "/home/test/test12/miniforge3")) / "envs" / conda_env / "bin" / "python"
    if not conda_python.is_file():
        raise FileNotFoundError(f"AppWorld conda env python not found: {conda_python}")

    script = textwrap.dedent(
        f"""
        import json
        import os
        import sys

        project_root = {str(appworld_project_root)!r}
        appworld_root = {str(appworld_root)!r}
        sys.path.insert(0, project_root)
        sys.path.insert(0, os.path.join(project_root, "vendor"))

        from malhtb_appworld.compat import install

        install()
        os.environ["APPWORLD_ROOT"] = appworld_root

        from appworld import update_root
        from appworld.evaluator import evaluate_task

        update_root(appworld_root)
        tracker = evaluate_task(
            task_id={task_id!r},
            experiment_name={experiment_name!r},
            suppress_errors=True,
            save_report=False,
        )
        print(json.dumps({{
            "success": tracker.success,
            "pass_count": tracker.pass_count,
            "fail_count": tracker.fail_count,
            "num_tests": tracker.num_tests,
            "pass_percentage": tracker.pass_percentage,
            "difficulty": tracker.difficulty,
        }}))
        """
    ).strip()

    proc = subprocess.run(
        [str(conda_python), "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "AppWorld evaluate_task failed")

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("AppWorld evaluate_task returned empty output")
    return json.loads(lines[-1])


def evaluate_appworld_official(
    task: dict[str, Any],
    run_artifacts: dict[str, Any],
    *,
    appworld_project_root: Path,
    appworld_root: Path,
) -> EvaluationResult:
    task_id = str(task.get("task_id", "unknown"))

    embedded = run_artifacts.get("appworld_eval") or run_artifacts.get("evaluation_report")
    if isinstance(embedded, dict):
        success = embedded.get("success", embedded.get("passed"))
        score = embedded.get("score")
        if score is None and "pass_percentage" in embedded:
            score = float(embedded["pass_percentage"]) / 100.0
        elif score is None and success is not None:
            score = 1.0 if success else 0.0
        return EvaluationResult(
            task_id=task_id,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_appworld_eval_dict"},
            raw=embedded,
        )

    report_path = run_artifacts.get("appworld_eval_path")
    if report_path and Path(str(report_path)).is_file():
        raw = json.loads(Path(str(report_path)).read_text(encoding="utf-8"))
        success = raw.get("success", raw.get("passed"))
        score = raw.get("score")
        if score is None and "pass_percentage" in raw:
            score = float(raw["pass_percentage"]) / 100.0
        return EvaluationResult(
            task_id=task_id,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_appworld_eval_path", "path": str(report_path)},
            raw=raw,
        )

    experiment_name = resolve_experiment_name(task, run_artifacts)
    dbs_path = task_output_dbs_path(appworld_root, experiment_name, task_id)
    if not dbs_path.is_dir() and not run_artifacts.get("force_official_eval"):
        return EvaluationResult(
            task_id=task_id,
            passed=None,
            score=None,
            details={
                "error": "missing AppWorld task output dbs for official evaluation",
                "expected_dbs_path": str(dbs_path),
            },
        )

    try:
        raw = invoke_official_evaluate_task(
            task_id=task_id,
            appworld_project_root=appworld_project_root,
            appworld_root=appworld_root,
            experiment_name=experiment_name,
            conda_env=str(run_artifacts.get("conda_env", DEFAULT_CONDA_ENV)),
            timeout_sec=int(run_artifacts.get("eval_timeout_sec", 120)),
        )
    except Exception as exc:
        return EvaluationResult(
            task_id=task_id,
            passed=None,
            score=None,
            details={"error": f"official AppWorld evaluate_task failed: {exc}"},
        )

    success = bool(raw.get("success"))
    pass_percentage = raw.get("pass_percentage")
    score = float(pass_percentage) / 100.0 if pass_percentage is not None else (1.0 if success else 0.0)
    return EvaluationResult(
        task_id=task_id,
        passed=success,
        score=score,
        details={
            "source": "official_appworld_evaluate_task",
            "experiment_name": experiment_name,
            "pass_count": raw.get("pass_count"),
            "num_tests": raw.get("num_tests"),
            "pass_percentage": pass_percentage,
        },
        raw=raw,
    )


def build_appworld_tools(task: dict[str, Any]) -> ToolRegistry:
    from malhtb_core.tool_wrapper import ACCESS_EXECUTE, ACCESS_READ, ToolRegistry, ToolWrapper
    from benchmark_adapters.runtime import appworld as appworld_runtime

    task_id = str(task.get("task_id", "unknown"))
    registry = ToolRegistry()

    registry.register(
        ToolWrapper(
            name="appworld_show_app_descriptions",
            description="Official AppWorld helper: apis.api_docs.show_app_descriptions()",
            parameters={"type": "object", "properties": {}},
            access_mode=ACCESS_READ,
            fn=lambda task=None, **_: appworld_runtime.show_app_descriptions(task or {}),
        )
    )
    registry.register(
        ToolWrapper(
            name="appworld_show_api_descriptions",
            description="Official AppWorld helper: apis.api_docs.show_api_descriptions(app_name=...)",
            parameters={
                "type": "object",
                "properties": {"app_name": {"type": "string"}},
                "required": ["app_name"],
            },
            access_mode=ACCESS_READ,
            fn=lambda app_name, task=None, **_: appworld_runtime.show_api_descriptions(task or {}, app_name),
        )
    )
    registry.register(
        ToolWrapper(
            name="appworld_execute",
            description="Official AppWorld Python REPL execution via AppWorld.execute(code).",
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
            access_mode=ACCESS_EXECUTE,
            allowed_agents=["executor", "single", "agent_0"],
            fn=lambda code, task=None, artifacts=None, **_: _appworld_execute(task or {}, code, artifacts),
        )
    )
    registry.register(
        ToolWrapper(
            name="harness_observe_trace",
            description="Read-only trace observation tool for planner/critic roles.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            access_mode=ACCESS_READ,
            allowed_agents=["planner", "critic", "executor", "single", "agent_0"],
            fn=lambda query="", task=None, artifacts=None, **_: {
                "benchmark": "appworld",
                "task_id": task_id,
                "query": query,
                "tool_results_count": len((artifacts or {}).get("tool_results", [])),
                "status": "observe_only",
            },
        )
    )
    return registry


def _appworld_execute(
    task: dict[str, Any],
    code: str,
    artifacts: dict[str, Any] | None,
) -> dict[str, Any]:
    from benchmark_adapters.runtime import appworld as appworld_runtime

    result = appworld_runtime.execute_code(task, code)
    if artifacts is not None:
        appworld_runtime.record_appworld_artifacts(task, artifacts)
        artifacts.setdefault("appworld_tool_outputs", []).append(result)
    return result
