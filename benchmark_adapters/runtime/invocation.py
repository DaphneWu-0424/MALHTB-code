"""Plan benchmark tool invocations from task context, role, and agent output."""

from __future__ import annotations

import re
from typing import Any

from malhtb_core.tool_wrapper import (
    ACCESS_EXECUTE,
    ACCESS_PLAN,
    ACCESS_READ,
    ToolWrapper,
)
from benchmark_adapters.runtime.appworld import (
    default_executor_code,
    extract_python_code,
    planner_bootstrap_code,
)

ToolCallPlan = tuple[str, dict[str, Any]]


def _infer_app_name(task: dict[str, Any]) -> str:
    instruction = str(task.get("instruction") or task.get("prompt") or "").lower()
    for app in ("spotify", "venmo", "gmail", "amazon", "file_system", "phone", "simple_note"):
        if app.replace("_", " ") in instruction or app in instruction:
            return app
    return "spotify"


def _action_from_agent_output(agent_output: str, *, fallback: str) -> str:
    text = agent_output.strip()
    if not text:
        return fallback
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.upper().startswith("STATUS:"):
            continue
        if len(line) >= 8:
            return line[:500]
    return text[:500] or fallback


def _message_from_agent_output(agent_output: str, task: dict[str, Any]) -> str:
    prompt = str(task.get("prompt") or task.get("instruction") or task.get("task_id", ""))
    action = _action_from_agent_output(agent_output, fallback=prompt)
    return action


def plan_tool_calls(
    *,
    benchmark: str,
    task: dict[str, Any],
    agent_role: str,
    agent_output: str,
    tools: list[ToolWrapper],
    access_modes: set[str] | None,
) -> list[ToolCallPlan]:
    """Return ordered (tool_name, kwargs) pairs for one agent turn."""
    available = {
        tool.name: tool
        for tool in tools
        if access_modes is None or tool.access_mode in access_modes
    }
    if not available:
        return []

    plans: list[ToolCallPlan] = []

    if benchmark == "appworld":
        if agent_role in {"planner", "single"} and "appworld_show_app_descriptions" in available:
            plans.append(("appworld_show_app_descriptions", {}))
        if agent_role in {"planner", "single"} and "appworld_show_api_descriptions" in available:
            plans.append(("appworld_show_api_descriptions", {"app_name": _infer_app_name(task)}))
        if agent_role in {"executor", "single"} and "appworld_execute" in available:
            code = extract_python_code(agent_output) or (
                default_executor_code(task) if agent_role == "single" else planner_bootstrap_code(task)
            )
            plans.append(("appworld_execute", {"code": code}))
        if agent_role == "critic" and "harness_observe_trace" in available:
            plans.append(("harness_observe_trace", {"query": _action_from_agent_output(agent_output, fallback="review")}))

    elif benchmark == "taubench":
        if "taubench_env_step" in available:
            action = _action_from_agent_output(
                agent_output,
                fallback=f"Complete benchmark task {task.get('task_id')}",
            )
            plans.append(("taubench_env_step", {"action": action}))

    elif benchmark == "mafbench":
        if "mafbench_tool_invoke" in available:
            tool_name = "direct_llm" if "direct_llm" in str(task.get("task_id", "")) else "crew_csqa"
            plans.append(
                (
                    "mafbench_tool_invoke",
                    {
                        "tool_name": tool_name,
                        "arguments": {"prompt": _message_from_agent_output(agent_output, task)},
                    },
                )
            )

    elif benchmark == "multiagentbench":
        if "marble_agent_step" in available:
            plans.append(("marble_agent_step", {"message": _message_from_agent_output(agent_output, task)}))

    # Fallback: invoke first eligible tool with schema defaults for unknown combinations.
    if not plans and available:
        tool = next(iter(available.values()))
        properties = tool.parameters.get("properties", {})
        required = tool.parameters.get("required", [])
        args: dict[str, Any] = {}
        for key in required:
            prop = properties.get(key, {})
            if prop.get("type") == "object":
                args[key] = {}
            elif key in {"action", "message", "query", "skill", "tool_name", "code"}:
                args[key] = _action_from_agent_output(agent_output, fallback=str(task.get("task_id", "smoke")))
            else:
                args[key] = "smoke"
        plans.append((tool.name, args))

    # Respect access modes again at the plan level.
    filtered: list[ToolCallPlan] = []
    for name, args in plans:
        tool = available.get(name)
        if tool is None:
            continue
        if access_modes is not None and tool.access_mode not in access_modes:
            continue
        filtered.append((name, args))
    return filtered
