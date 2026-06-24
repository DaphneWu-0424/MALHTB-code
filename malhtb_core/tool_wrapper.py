"""Tool registration, permission-aware wrappers, and traced invocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from malhtb_core.logger import TraceLogger
from malhtb_core.schema import AgentRole

ToolFn = Callable[..., Any]

# Access modes for tools.
ACCESS_EXECUTE = "execute"
ACCESS_READ = "read"
ACCESS_PLAN = "plan"

# Default role-based tool permissions.
ROLE_ACCESS: dict[str, set[str]] = {
    AgentRole.PLANNER.value: {ACCESS_PLAN, ACCESS_READ},
    AgentRole.EXECUTOR.value: {ACCESS_EXECUTE, ACCESS_READ},
    AgentRole.CRITIC.value: {ACCESS_READ},
    AgentRole.SINGLE.value: {ACCESS_EXECUTE, ACCESS_READ},
}


class ToolPermissionError(PermissionError):
    """Raised when an agent attempts a tool call without permission."""


@dataclass
class ToolWrapper:
    name: str
    description: str
    allowed_agents: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    fn: ToolFn | None = None
    access_mode: str = ACCESS_EXECUTE

    def call(self, agent_name: str, **kwargs: Any) -> Any:
        """Invoke tool with permission checks and trace events."""
        logger = kwargs.pop("_logger", None)
        agent_roles: dict[str, str] = kwargs.pop("_agent_roles", {})
        task = kwargs.pop("_task", None)
        artifacts = kwargs.pop("_artifacts", None)
        run_config = kwargs.pop("_run_config", None)
        if logger is None:
            raise RuntimeError(
                f"ToolWrapper '{self.name}' requires TraceLogger; use ToolRegistry.call() or pass _logger"
            )

        try:
            self._check_permission(agent_name, agent_roles)
        except ToolPermissionError as exc:
            logger.log_error(
                stage="tool_call",
                agent=agent_name,
                message=str(exc),
            )
            raise

        logger.log_tool_call(agent=agent_name, tool=self.name, args=kwargs, access_mode=self.access_mode)

        try:
            if self.fn is None:
                raise RuntimeError(f"Tool '{self.name}' has no callable bound")
            call_kwargs = dict(kwargs)
            if task is not None and "task" not in call_kwargs:
                call_kwargs["task"] = task
            if artifacts is not None and "artifacts" not in call_kwargs:
                call_kwargs["artifacts"] = artifacts
            if run_config is not None and "run_config" not in call_kwargs:
                call_kwargs["run_config"] = run_config
            result = self.fn(**call_kwargs)
            logger.log_tool_result(
                agent=agent_name,
                tool=self.name,
                status="ok",
                summary=str(result)[:500],
            )
            if artifacts is not None:
                artifacts.setdefault("tool_results", []).append(
                    {"tool": self.name, "agent": agent_name, "args": kwargs, "result": result}
                )
            return result
        except Exception as exc:
            logger.log_error(stage="tool_call", agent=agent_name, message=str(exc))
            raise

    def _check_permission(self, agent_name: str, agent_roles: dict[str, str]) -> None:
        role = agent_roles.get(agent_name, agent_name)
        if self.allowed_agents:
            allowed = set(self.allowed_agents)
            if agent_name not in allowed and role not in allowed:
                raise ToolPermissionError(
                    f"Agent '{agent_name}' (role={role}) is not in allowed_agents for tool '{self.name}'"
                )

        permitted = ROLE_ACCESS.get(role, ROLE_ACCESS[AgentRole.SINGLE.value])
        if self.access_mode not in permitted:
            raise ToolPermissionError(
                f"Agent '{agent_name}' (role={role}) cannot use {self.access_mode} tool '{self.name}'"
            )


@dataclass
class ToolSpec:
    """Legacy spec helper; converted to ToolWrapper on registration."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    fn: ToolFn | None = None
    allowed_agents: list[str] = field(default_factory=list)
    access_mode: str = ACCESS_EXECUTE

    def to_wrapper(self) -> ToolWrapper:
        return ToolWrapper(
            name=self.name,
            description=self.description,
            allowed_agents=list(self.allowed_agents),
            parameters=dict(self.parameters),
            fn=self.fn,
            access_mode=self.access_mode,
        )


class ToolRegistry:
    """Registry of permission-aware benchmark tools."""

    def __init__(
        self,
        logger: TraceLogger | None = None,
        agent_roles: dict[str, str] | None = None,
    ) -> None:
        self._tools: dict[str, ToolWrapper] = {}
        self.logger = logger
        self.agent_roles = agent_roles or {}
        self.task: dict[str, Any] | None = None
        self.artifacts: dict[str, Any] | None = None
        self.run_config: dict[str, Any] | None = None

    def bind_context(
        self,
        logger: TraceLogger,
        agent_roles: dict[str, str] | None = None,
    ) -> ToolRegistry:
        self.logger = logger
        if agent_roles is not None:
            self.agent_roles = agent_roles
        return self

    def bind_run_context(
        self,
        *,
        task: dict[str, Any],
        artifacts: dict[str, Any],
        run_config: dict[str, Any],
    ) -> ToolRegistry:
        self.task = task
        self.artifacts = artifacts
        self.run_config = run_config
        artifacts.setdefault("tool_results", [])
        artifacts["run_id"] = str(run_config.get("run_id", artifacts.get("run_id", "unknown")))
        return self

    def register(self, spec: ToolWrapper | ToolSpec) -> None:
        wrapper = spec if isinstance(spec, ToolWrapper) else spec.to_wrapper()
        self._tools[wrapper.name] = wrapper

    def get(self, name: str) -> ToolWrapper:
        if name not in self._tools:
            raise KeyError(f"Tool not registered: {name}")
        return self._tools[name]

    def list_tools(self) -> list[ToolWrapper]:
        return list(self._tools.values())

    def call(self, name: str, agent_name: str, **kwargs: Any) -> Any:
        if self.logger is None:
            raise RuntimeError("ToolRegistry requires logger; call bind_context(logger, agent_roles) first")
        return self.get(name).call(
            agent_name,
            _logger=self.logger,
            _agent_roles=self.agent_roles,
            _task=self.task,
            _artifacts=self.artifacts,
            _run_config=self.run_config,
            **kwargs,
        )

    def invoke(self, name: str, arguments: dict[str, Any], agent_name: str = "system") -> Any:
        """Backward-compatible invoke path with explicit agent attribution."""
        return self.call(name, agent_name, **arguments)

    def to_openai_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]


def agent_roles_from_topology(agents: list[dict[str, Any]]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for agent in agents:
        agent_id = str(agent.get("id", "unknown"))
        roles[agent_id] = str(agent.get("role", AgentRole.SINGLE.value))
    return roles


def default_tool_args(tool: ToolWrapper | ToolSpec) -> dict[str, Any]:
    parameters = tool.parameters if isinstance(tool, ToolWrapper) else tool.parameters
    required = parameters.get("required", [])
    properties = parameters.get("properties", {})
    args: dict[str, Any] = {}
    for key in required:
        prop = properties.get(key, {})
        prop_type = prop.get("type", "string")
        if prop_type == "object":
            args[key] = {}
        else:
            args[key] = "smoke"
    return args
