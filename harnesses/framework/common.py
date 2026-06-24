"""Shared helpers for official framework topology runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from malhtb_core.budget import RunBudget, load_budget_calibration, resolve_run_budget
from malhtb_core.logger import TraceLogger
from malhtb_core.model_client import ModelClient, create_model_client, estimate_tokens
from malhtb_core.prompts import build_agent_system_prompt
from malhtb_core.tool_wrapper import (
    ACCESS_EXECUTE,
    ACCESS_PLAN,
    ACCESS_READ,
    ToolPermissionError,
    ToolRegistry,
    agent_roles_from_topology,
    default_tool_args,
)
from harnesses.runtime import ExecutionStats

MALHTB_ROOT = Path(__file__).resolve().parents[2]

TOPOLOGY_SINGLE = "single_agent"
TOPOLOGY_PE = "planner_executor"
TOPOLOGY_PEC = "planner_executor_critic"


def task_prompt(task: dict[str, Any]) -> str:
    task_id = str(task.get("task_id", "unknown"))
    return str(
        task.get("prompt")
        or task.get("instruction")
        or task.get("specs", {}).get("instruction")
        or f"Run benchmark task {task_id}"
    )


def agent_by_id(agents: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(agent.get("id")): agent for agent in agents}


def max_revisions(topology: dict[str, Any]) -> int:
    settings = topology.get("settings", {})
    if "max_revisions" in settings:
        return max(0, int(settings["max_revisions"]))
    for edge in topology.get("edges", []):
        if edge.get("type") == "revise" and "max_loops" in edge:
            return max(0, int(edge["max_loops"]))
    return 1


def scaffold_response(
    *,
    framework: str,
    role: str,
    agent_id: str,
    revisions_used: int = 0,
    is_revision_executor_pass: bool = False,
) -> str:
    if role == "single":
        return f"[{framework}] agent={agent_id} final answer scaffold.\nSTATUS: complete"
    if role == "planner":
        return (
            f"[{framework}] PLAN: analyze task, execute via tools, verify outcome.\n"
            "1. Inspect available APIs\n2. Execute required actions\n3. Verify result\n"
            "STATUS: plan_ready"
        )
    if role == "executor":
        suffix = " (revision pass)" if is_revision_executor_pass else ""
        return (
            f"[{framework}] EXECUTION{suffix}: benchmark tools invoked by {agent_id}.\n"
            "STATUS: executed"
        )
    if role == "critic":
        if revisions_used == 0:
            return (
                f"[{framework}] REVIEW: execution incomplete; request one revision.\n"
                "REVISION_REQUIRED: refine execution details.\nSTATUS: needs_revision"
            )
        return f"[{framework}] REVIEW: execution acceptable after revision.\nSTATUS: approved"
    return f"[{framework}] agent={agent_id} acknowledged task scaffold."


def critic_requests_revision(content: str) -> bool:
    upper = content.upper()
    return "REVISION_REQUIRED" in upper or "STATUS: NEEDS_REVISION" in upper


def execute_benchmark_tools_for_agent(
    tools: ToolRegistry,
    agent_name: str,
    agent_role: str,
    stats: ExecutionStats,
    max_steps: int,
    *,
    task: dict[str, Any],
    agent_output: str,
    access_modes: set[str] | None = None,
) -> None:
    from benchmark_adapters.runtime.invocation import plan_tool_calls

    benchmark = str(task.get("benchmark", "unknown"))
    for tool_name, args in plan_tool_calls(
        benchmark=benchmark,
        task=task,
        agent_role=agent_role,
        agent_output=agent_output,
        tools=tools.list_tools(),
        access_modes=access_modes,
    ):
        if stats.tool_calls >= max_steps:
            break
        try:
            tools.call(tool_name, agent_name, **args)
            stats.tool_calls += 1
        except ToolPermissionError:
            stats.permission_denials = getattr(stats, "permission_denials", 0) + 1
        except Exception:
            continue


def execute_tools_for_agent(
    tools: ToolRegistry,
    agent_name: str,
    stats: ExecutionStats,
    max_steps: int,
    *,
    task: dict[str, Any] | None = None,
    agent_role: str = "single",
    agent_output: str = "",
    access_modes: set[str] | None = None,
) -> None:
    if task is not None:
        execute_benchmark_tools_for_agent(
            tools,
            agent_name,
            agent_role,
            stats,
            max_steps,
            task=task,
            agent_output=agent_output,
            access_modes=access_modes,
        )
        return

    for tool in tools.list_tools():
        if stats.tool_calls >= max_steps:
            break
        if access_modes is not None and tool.access_mode not in access_modes:
            continue
        try:
            tools.call(tool.name, agent_name, **default_tool_args(tool))
            stats.tool_calls += 1
        except ToolPermissionError:
            stats.permission_denials = getattr(stats, "permission_denials", 0) + 1
        except Exception:
            continue


def run_agent_tools(
    *,
    tools: ToolRegistry,
    agent: dict[str, Any],
    task: dict[str, Any],
    agent_output: str,
    stats: ExecutionStats,
    max_steps: int,
    access_modes: set[str] | None = None,
) -> None:
    execute_tools_for_agent(
        tools,
        str(agent.get("id", "agent")),
        stats,
        max_steps,
        task=task,
        agent_role=str(agent.get("role", "single")),
        agent_output=agent_output,
        access_modes=access_modes,
    )


def finalize_artifacts(
    artifacts: dict[str, Any],
    *,
    topology_name: str,
    final_answer: str,
    revision_count: int = 0,
) -> dict[str, Any]:
    artifacts["topology"] = topology_name
    artifacts["final_answer"] = final_answer
    artifacts["final_action"] = final_answer
    artifacts["revision_count"] = revision_count
    artifacts["harness_phase"] = "topology"
    return artifacts


def log_execution_context(
    *,
    logger: TraceLogger,
    framework: str,
    topology_name: str,
    agents: list[dict[str, Any]],
    roles: dict[str, str],
    tools: ToolRegistry,
    max_steps: int,
    model_client: ModelClient,
    enable_model_call: bool,
    max_revisions: int | None = None,
    framework_runtime: str | None = None,
) -> None:
    value: dict[str, Any] = {
        "framework": framework,
        "framework_runtime": framework_runtime or framework,
        "topology": topology_name,
        "agent_ids": [agent.get("id") for agent in agents],
        "agent_roles": roles,
        "tool_names": [tool.name for tool in tools.list_tools()],
        "max_steps": max_steps,
        "model": model_client.config.model_name,
        "api_base": model_client.config.api_base,
        "enable_model_call": enable_model_call,
    }
    if max_revisions is not None:
        value["max_revisions"] = max_revisions
    logger.log_state_update(agent="system", key="execution_context", value=value)


def agent_system_prompt(
    *,
    agent: dict[str, Any],
    framework: str,
    topology_name: str,
    malhtb_root: Path | None = None,
) -> str:
    agent_id = str(agent.get("id", "agent"))
    role = str(agent.get("role", "single"))
    template_path = str(agent.get("prompt_template", f"prompts/{role}_v1.txt"))
    return build_agent_system_prompt(
        agent_id=agent_id,
        role=role,
        template_path=template_path,
        framework=framework,
        topology_name=topology_name,
        malhtb_root=str(malhtb_root or MALHTB_ROOT),
    )


def prepare_topology_run(
    *,
    framework: str,
    task: dict[str, Any],
    topology: dict[str, Any],
    agents: list[dict[str, Any]],
    tools: ToolRegistry,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    logger: TraceLogger,
    framework_runtime: str,
    stats: ExecutionStats,
) -> tuple[dict[str, Any], ModelClient, dict[str, str], int, bool, str]:
    task_id = str(task.get("task_id", "unknown"))
    topology_name = str(topology.get("name", TOPOLOGY_SINGLE))
    max_steps = int(run_config.get("max_steps", topology.get("settings", {}).get("max_rounds", 1)))
    enable_model_call = bool(run_config.get("enable_model_call", False))
    model_client = create_model_client(model_config)
    roles = agent_roles_from_topology(agents)
    tools.bind_context(logger, roles)
    artifacts: dict[str, Any] = {
        "framework": framework,
        "framework_runtime": framework_runtime,
        "task_id": task_id,
        "agent_outputs": {},
    }
    enriched_run_config = {
        **run_config,
        "model": model_client.config.model_name,
        "api_base": model_client.config.api_base,
    }
    tools.bind_run_context(task=task, artifacts=artifacts, run_config=enriched_run_config)

    log_execution_context(
        logger=logger,
        framework=framework,
        topology_name=topology_name,
        agents=agents,
        roles=roles,
        tools=tools,
        max_steps=max_steps,
        model_client=model_client,
        enable_model_call=enable_model_call,
        framework_runtime=framework_runtime,
    )
    return artifacts, model_client, roles, max_steps, enable_model_call, topology_name


def attach_run_budget(
    *,
    task: dict[str, Any],
    topology_name: str,
    run_config: dict[str, Any],
    logger: TraceLogger,
    stats: ExecutionStats,
) -> RunBudget:
    """Resolve per-run budget caps and log them into the trace."""
    calibration = run_config.get("_budget_calibration_data")
    if calibration is None:
        calibration = load_budget_calibration(run_config.get("budget_calibration"))
    benchmark = str(run_config.get("benchmark", task.get("benchmark", "unknown")))
    run_budget = resolve_run_budget(
        benchmark=benchmark,
        topology=topology_name,
        budget_profile=str(run_config.get("budget_profile", "default")),
        setting_id=run_config.get("setting_id"),
        calibration=calibration,
        overrides=run_config.get("budget_overrides"),
    )
    stats.budget_profile = run_budget.profile
    stats.setting_id = run_budget.setting_id
    logger.log_state_update(agent="system", key="run_budget", value=run_budget.to_dict())
    return run_budget


def record_communication(
    logger: TraceLogger,
    stats: ExecutionStats,
    *,
    from_agent: str,
    to_agent: str,
    content: str,
) -> None:
    tokens = estimate_tokens(content)
    logger.log_agent_message(
        from_agent=from_agent,
        to_agent=to_agent,
        content=content,
        tokens=tokens,
    )
    stats.communication_tokens += tokens
