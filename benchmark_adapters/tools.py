"""Shared helpers for benchmark adapter tool wiring."""

from __future__ import annotations

from typing import Any, Callable

from malhtb_core.tool_wrapper import ACCESS_EXECUTE, ACCESS_READ, ToolRegistry, ToolWrapper

ToolBuilder = Callable[..., Any]


def build_tool_registry(
    specs: list[tuple[str, str, dict[str, Any], ToolBuilder]],
    *,
    access_mode: str = ACCESS_EXECUTE,
    allowed_agents: list[str] | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    for name, description, parameters, fn in specs:
        registry.register(
            ToolWrapper(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
                access_mode=access_mode,
                allowed_agents=list(allowed_agents or []),
            )
        )
    return registry
