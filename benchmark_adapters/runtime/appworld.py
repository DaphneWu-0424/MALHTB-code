"""Real AppWorld API execution via malhtb-appworld conda env."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from benchmark_adapters.appworld_bridge import DEFAULT_EXPERIMENT_NAME
from benchmark_adapters.runtime.subprocess_bridge import run_python_script

DEFAULT_APPWORLD_ENV = "malhtb-appworld"


def _project_paths(task: dict[str, Any]) -> tuple[Path, Path]:
    project_root = Path(str(task.get("appworld_project_root", "")))
    appworld_root = Path(str(task.get("appworld_root", "")))
    if not project_root.is_dir() or not appworld_root.is_dir():
        raise FileNotFoundError("AppWorld task missing appworld_project_root/appworld_root")
    return project_root, appworld_root


def _invoke_appworld(
    task: dict[str, Any],
    *,
    action: str,
    payload: dict[str, Any] | None = None,
    experiment_name: str | None = None,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    project_root, appworld_root = _project_paths(task)
    task_id = str(task.get("task_id", "unknown"))
    experiment_name = experiment_name or str(task.get("experiment_name", DEFAULT_EXPERIMENT_NAME))
    action_payload = json.dumps({"action": action, "payload": payload or {}})

    script = textwrap.dedent(
        f"""
        import json
        import os
        import sys

        project_root = {str(project_root)!r}
        appworld_root = {str(appworld_root)!r}
        sys.path.insert(0, project_root)
        sys.path.insert(0, os.path.join(project_root, "vendor"))

        from malhtb_appworld.compat import install
        install()
        os.environ["APPWORLD_ROOT"] = appworld_root

        from appworld import AppWorld, update_root
        update_root(appworld_root)

        req = json.loads({action_payload!r})
        action = req["action"]
        payload = req.get("payload") or {{}}
        task_id = {task_id!r}
        experiment_name = {experiment_name!r}

        with AppWorld(task_id=task_id, experiment_name=experiment_name) as world:
            if action == "show_app_descriptions":
                result = world.apis.api_docs.show_app_descriptions()
            elif action == "show_api_descriptions":
                result = world.apis.api_docs.show_api_descriptions(app_name=payload["app_name"])
            elif action == "execute":
                result = world.execute(payload["code"])
            else:
                raise ValueError(f"unsupported action: {{action}}")

        print(json.dumps({{"ok": True, "action": action, "result": result}}))
        """
    ).strip()

    return run_python_script(env_name=DEFAULT_APPWORLD_ENV, script=script, timeout_sec=timeout_sec)


def show_app_descriptions(task: dict[str, Any]) -> dict[str, Any]:
    return _invoke_appworld(task, action="show_app_descriptions")


def show_api_descriptions(task: dict[str, Any], app_name: str) -> dict[str, Any]:
    return _invoke_appworld(task, action="show_api_descriptions", payload={"app_name": app_name})


def execute_code(task: dict[str, Any], code: str, *, experiment_name: str | None = None) -> dict[str, Any]:
    return _invoke_appworld(
        task,
        action="execute",
        payload={"code": code},
        experiment_name=experiment_name,
    )


def extract_python_code(agent_output: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", agent_output, flags=re.IGNORECASE | re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return None


def default_executor_code(task: dict[str, Any]) -> str:
    """Bootstrap code when the agent did not emit an executable block."""
    instruction = str(task.get("instruction") or task.get("prompt") or "")
    preview = instruction.replace("'", "\\'")[:200]
    return (
        "apps.api_docs.show_app_descriptions()\n"
        f"# harness bootstrap for task instruction preview: {preview}"
    )


def planner_bootstrap_code(task: dict[str, Any]) -> str:
    return "apps.api_docs.show_app_descriptions()"


def record_appworld_artifacts(task: dict[str, Any], artifacts: dict[str, Any]) -> None:
    experiment_name = str(task.get("experiment_name", DEFAULT_EXPERIMENT_NAME))
    artifacts["experiment_name"] = experiment_name
    artifacts["force_official_eval"] = True
    artifacts.setdefault("appworld_eval", {})
