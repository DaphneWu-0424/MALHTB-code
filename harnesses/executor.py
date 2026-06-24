"""Shared topology execution helpers used by all harness adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from malhtb_core.logger import TraceLogger
from malhtb_core.model_client import create_model_client, estimate_tokens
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

MALHTB_ROOT = Path(__file__).resolve().parents[1]

TOPOLOGY_SINGLE = "single_agent"
TOPOLOGY_PEC = "planner_executor_critic"


def _task_prompt(task: dict[str, Any]) -> str:
    task_id = str(task.get("task_id", "unknown"))
    return str(
        task.get("prompt")
        or task.get("instruction")
        or task.get("specs", {}).get("instruction")
        or f"Run benchmark task {task_id}"
    )


def _agent_by_id(agents: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(agent.get("id")): agent for agent in agents}


def _max_revisions(topology: dict[str, Any]) -> int:
    settings = topology.get("settings", {})
    if "max_revisions" in settings:
        return max(0, int(settings["max_revisions"]))
    for edge in topology.get("edges", []):
        if edge.get("type") == "revise" and "max_loops" in edge:
            return max(0, int(edge["max_loops"]))
    return 1


def _tool_owner(topology: dict[str, Any], agents: list[dict[str, Any]]) -> str:
    owner = topology.get("settings", {}).get("tool_owner")
    if owner:
        return str(owner)
    for agent in agents:
        if str(agent.get("role")) == "executor":
            return str(agent.get("id", "executor"))
    if agents:
        return str(agents[0].get("id", "agent_0"))
    return "system"


def _scaffold_response(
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
        return f"[{framework}] EXECUTION{suffix}: benchmark tools invoked by {agent_id}.\nSTATUS: executed"
    if role == "critic":
        if revisions_used == 0:
            return (
                f"[{framework}] REVIEW: execution incomplete; request one revision.\n"
                "REVISION_REQUIRED: refine execution details.\nSTATUS: needs_revision"
            )
        return f"[{framework}] REVIEW: execution acceptable after revision.\nSTATUS: approved"
    return f"[{framework}] agent={agent_id} acknowledged task scaffold."


def _critic_requests_revision(content: str) -> bool:
    upper = content.upper()
    return "REVISION_REQUIRED" in upper or "STATUS: NEEDS_REVISION" in upper


def _execute_tools_for_agent(
    tools: ToolRegistry,
    agent_name: str,
    stats: ExecutionStats,
    max_steps: int,
    *,
    access_modes: set[str] | None = None,
    task: dict[str, Any] | None = None,
    agent: dict[str, Any] | None = None,
    agent_output: str = "",
) -> None:
    if task is not None and agent is not None:
        from harnesses.framework.common import run_agent_tools

        run_agent_tools(
            tools=tools,
            agent=agent,
            task=task,
            agent_output=agent_output,
            stats=stats,
            max_steps=max_steps,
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


def _log_handoff(
    logger: TraceLogger,
    *,
    from_agent: str,
    to_agent: str,
    handoff_type: str,
    content: str,
) -> None:
    logger.log_handoff(
        from_agent=from_agent,
        to_agent=to_agent,
        handoff_type=handoff_type,
        content=content,
    )


def _run_agent(
    *,
    framework: str,
    topology_name: str,
    agent: dict[str, Any],
    inbound_content: str,
    from_agent: str,
    handoff_type: str | None,
    model_client: Any,
    logger: TraceLogger,
    stats: ExecutionStats,
    enable_model_call: bool,
    artifacts: dict[str, Any],
    scaffold_context: dict[str, Any] | None = None,
    malhtb_root: Path | None = None,
) -> str:
    agent_id = str(agent.get("id", "agent"))
    role = str(agent.get("role", "single"))
    template_path = str(agent.get("prompt_template", f"prompts/{role}_v1.txt"))
    scaffold_context = scaffold_context or {}

    if handoff_type and from_agent != "user":
        _log_handoff(
            logger,
            from_agent=from_agent,
            to_agent=agent_id,
            handoff_type=handoff_type,
            content=inbound_content,
        )

    inbound_tokens = estimate_tokens(inbound_content)
    logger.log_agent_message(
        from_agent=from_agent,
        to_agent=agent_id,
        content=inbound_content,
        tokens=inbound_tokens,
    )
    stats.communication_tokens += inbound_tokens

    system_prompt = build_agent_system_prompt(
        agent_id=agent_id,
        role=role,
        template_path=template_path,
        framework=framework,
        topology_name=topology_name,
        malhtb_root=str(malhtb_root or MALHTB_ROOT),
    )
    user_prompt = (
        f"Task context:\n{inbound_content}\n\n"
        f"Respond according to your role instructions."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    scaffold_content = _scaffold_response(
        framework=framework,
        role=role,
        agent_id=agent_id,
        revisions_used=int(scaffold_context.get("revisions_used", 0)),
        is_revision_executor_pass=bool(scaffold_context.get("is_revision_executor_pass", False)),
    )

    try:
        model_result = model_client.complete(
            messages,
            agent=agent_id,
            logger=logger,
            enabled=enable_model_call,
            scaffold_content=scaffold_content,
        )
    except Exception as exc:
        logger.log_error(stage="model_call", agent=agent_id, message=str(exc))
        stats.error = str(exc)
        raise

    assistant_content = model_result.content
    stats.total_tokens += model_result.prompt_tokens + model_result.completion_tokens

    outbound_tokens = estimate_tokens(assistant_content)
    logger.log_agent_message(
        from_agent=agent_id,
        to_agent="user",
        content=assistant_content,
        tokens=outbound_tokens,
    )
    stats.communication_tokens += outbound_tokens

    logger.log_state_update(
        agent=agent_id,
        key="role_output",
        value={"role": role, "status": "completed"},
    )

    artifacts.setdefault("agent_outputs", {})[agent_id] = assistant_content
    return assistant_content


def _log_execution_context(
    *,
    logger: TraceLogger,
    framework: str,
    topology_name: str,
    agents: list[dict[str, Any]],
    roles: dict[str, str],
    tools: ToolRegistry,
    max_steps: int,
    model_client: Any,
    enable_model_call: bool,
    max_revisions: int | None = None,
) -> None:
    value: dict[str, Any] = {
        "framework": framework,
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


def _finalize_artifacts(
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


def run_single_agent_topology(
    *,
    framework: str,
    task: dict[str, Any],
    topology: dict[str, Any],
    agents: list[dict[str, Any]],
    tools: ToolRegistry,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    logger: TraceLogger,
    stats: ExecutionStats,
) -> dict[str, Any]:
    """Single-agent baseline: one agent with full tool access -> final answer -> evaluator."""
    if len(agents) != 1:
        raise ValueError(f"single_agent topology requires exactly one agent, got {len(agents)}")

    task_id = str(task.get("task_id", "unknown"))
    topology_name = str(topology.get("name", TOPOLOGY_SINGLE))
    max_steps = int(run_config.get("max_steps", topology.get("settings", {}).get("max_rounds", 1)))
    enable_model_call = bool(run_config.get("enable_model_call", False))
    model_client = create_model_client(model_config)
    roles = agent_roles_from_topology(agents)
    tools.bind_context(logger, roles)

    agent = agents[0]
    agent_id = str(agent.get("id", "agent_0"))

    _log_execution_context(
        logger=logger,
        framework=framework,
        topology_name=topology_name,
        agents=agents,
        roles=roles,
        tools=tools,
        max_steps=max_steps,
        model_client=model_client,
        enable_model_call=enable_model_call,
    )

    artifacts: dict[str, Any] = {
        "framework": framework,
        "task_id": task_id,
        "agent_outputs": {},
    }
    enriched_run_config = {
        **run_config,
        "model": model_client.config.model_name,
        "api_base": model_client.config.api_base,
    }
    tools.bind_run_context(task=task, artifacts=artifacts, run_config=enriched_run_config)

    task_content = _task_prompt(task)
    final_output = _run_agent(
        framework=framework,
        topology_name=topology_name,
        agent=agent,
        inbound_content=task_content,
        from_agent="user",
        handoff_type=None,
        model_client=model_client,
        logger=logger,
        stats=stats,
        enable_model_call=enable_model_call,
        artifacts=artifacts,
    )

    _execute_tools_for_agent(
        tools,
        agent_id,
        stats,
        max_steps,
        access_modes={ACCESS_EXECUTE, ACCESS_READ, ACCESS_PLAN},
        task=task,
        agent=agent,
        agent_output=final_output,
    )

    logger.log_state_update(
        agent=agent_id,
        key="final_output",
        value={"status": "complete", "agent": agent_id},
    )

    artifacts["permission_denials"] = getattr(stats, "permission_denials", 0)
    return _finalize_artifacts(artifacts, topology_name=topology_name, final_answer=final_output)


def run_planner_executor_critic_topology(
    *,
    framework: str,
    task: dict[str, Any],
    topology: dict[str, Any],
    agents: list[dict[str, Any]],
    tools: ToolRegistry,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    logger: TraceLogger,
    stats: ExecutionStats,
) -> dict[str, Any]:
    """PEC flow: planner -> executor -> critic -> [executor revision x1] -> final -> evaluator."""
    task_id = str(task.get("task_id", "unknown"))
    topology_name = str(topology.get("name", TOPOLOGY_PEC))
    max_steps = int(run_config.get("max_steps", topology.get("settings", {}).get("max_rounds", 6)))
    max_revisions = _max_revisions(topology)
    enable_model_call = bool(run_config.get("enable_model_call", False))
    model_client = create_model_client(model_config)
    roles = agent_roles_from_topology(agents)
    tools.bind_context(logger, roles)

    agent_map = _agent_by_id(agents)
    required = ("planner", "executor", "critic")
    for agent_id in required:
        if agent_id not in agent_map:
            raise ValueError(f"planner_executor_critic topology missing agent id '{agent_id}'")

    planner = agent_map["planner"]
    executor = agent_map["executor"]
    critic = agent_map["critic"]
    executor_id = str(executor.get("id", "executor"))
    critic_id = str(critic.get("id", "critic"))

    _log_execution_context(
        logger=logger,
        framework=framework,
        topology_name=topology_name,
        agents=agents,
        roles=roles,
        tools=tools,
        max_steps=max_steps,
        model_client=model_client,
        enable_model_call=enable_model_call,
        max_revisions=max_revisions,
    )

    artifacts: dict[str, Any] = {
        "framework": framework,
        "task_id": task_id,
        "agent_outputs": {},
    }
    enriched_run_config = {
        **run_config,
        "model": model_client.config.model_name,
        "api_base": model_client.config.api_base,
    }
    tools.bind_run_context(task=task, artifacts=artifacts, run_config=enriched_run_config)

    task_content = _task_prompt(task)

    plan = _run_agent(
        framework=framework,
        topology_name=topology_name,
        agent=planner,
        inbound_content=task_content,
        from_agent="user",
        handoff_type=None,
        model_client=model_client,
        logger=logger,
        stats=stats,
        enable_model_call=enable_model_call,
        artifacts=artifacts,
    )
    _execute_tools_for_agent(
        tools,
        str(planner.get("id", "planner")),
        stats,
        max_steps,
        access_modes={ACCESS_READ, ACCESS_PLAN},
        task=task,
        agent=planner,
        agent_output=plan,
    )

    exec_result = _run_agent(
        framework=framework,
        topology_name=topology_name,
        agent=executor,
        inbound_content=plan,
        from_agent=str(planner.get("id", "planner")),
        handoff_type="handoff",
        model_client=model_client,
        logger=logger,
        stats=stats,
        enable_model_call=enable_model_call,
        artifacts=artifacts,
    )
    _execute_tools_for_agent(
        tools,
        executor_id,
        stats,
        max_steps,
        access_modes={ACCESS_EXECUTE},
        task=task,
        agent=executor,
        agent_output=exec_result,
    )

    revisions_used = 0
    critic_input = exec_result
    final_output = exec_result

    while True:
        critic_out = _run_agent(
            framework=framework,
            topology_name=topology_name,
            agent=critic,
            inbound_content=critic_input,
            from_agent=executor_id,
            handoff_type="review",
            model_client=model_client,
            logger=logger,
            stats=stats,
            enable_model_call=enable_model_call,
            artifacts=artifacts,
            scaffold_context={"revisions_used": revisions_used},
        )
        _execute_tools_for_agent(
            tools,
            critic_id,
            stats,
            max_steps,
            access_modes={ACCESS_READ},
            task=task,
            agent=critic,
            agent_output=critic_out,
        )

        if _critic_requests_revision(critic_out) and revisions_used < max_revisions:
            revisions_used += 1
            logger.log_state_update(
                agent=critic_id,
                key="revision_requested",
                value={"count": revisions_used, "max_revisions": max_revisions},
            )

            exec_result = _run_agent(
                framework=framework,
                topology_name=topology_name,
                agent=executor,
                inbound_content=critic_out,
                from_agent=critic_id,
                handoff_type="revise",
                model_client=model_client,
                logger=logger,
                stats=stats,
                enable_model_call=enable_model_call,
                artifacts=artifacts,
                scaffold_context={"is_revision_executor_pass": True},
            )
            _execute_tools_for_agent(
                tools,
                executor_id,
                stats,
                max_steps,
                access_modes={ACCESS_EXECUTE},
                task=task,
                agent=executor,
                agent_output=exec_result,
            )
            critic_input = exec_result
            final_output = exec_result
            continue

        final_output = critic_out if "approved" in critic_out.lower() else exec_result
        break

    logger.log_state_update(
        agent="system",
        key="final_output",
        value={
            "status": "complete",
            "revision_count": revisions_used,
            "final_agent": critic_id if revisions_used else executor_id,
        },
    )

    artifacts["permission_denials"] = getattr(stats, "permission_denials", 0)
    return _finalize_artifacts(
        artifacts,
        topology_name=topology_name,
        final_answer=final_output,
        revision_count=revisions_used,
    )


def execute_topology(
    *,
    framework: str,
    task: dict[str, Any],
    topology: dict[str, Any],
    agents: list[dict[str, Any]],
    tools: ToolRegistry,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    logger: TraceLogger,
    stats: ExecutionStats,
) -> dict[str, Any]:
    """Dispatch to the fixed topology runner shared by all harness adapters."""
    topology_name = str(topology.get("name", TOPOLOGY_SINGLE))
    if topology_name == TOPOLOGY_PEC:
        return run_planner_executor_critic_topology(
            framework=framework,
            task=task,
            topology=topology,
            agents=agents,
            tools=tools,
            model_config=model_config,
            run_config=run_config,
            logger=logger,
            stats=stats,
        )
    return run_single_agent_topology(
        framework=framework,
        task=task,
        topology=topology,
        agents=agents,
        tools=tools,
        model_config=model_config,
        run_config=run_config,
        logger=logger,
        stats=stats,
    )
