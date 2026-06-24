"""MALHTB unified multi-agent harness core library."""

from malhtb_core.logger import RunSummary, TraceLogger, trace_run_dir
from malhtb_core.model_client import (
    MALHTB_API_BASE_ENV,
    MALHTB_API_KEY_ENV,
    MALHTB_MODEL_NAME_ENV,
    ModelCallResult,
    ModelClient,
    ModelConfig,
    create_model_client,
    estimate_tokens,
)
from malhtb_core.tool_wrapper import (
    ACCESS_EXECUTE,
    ACCESS_PLAN,
    ACCESS_READ,
    ToolPermissionError,
    ToolRegistry,
    ToolSpec,
    ToolWrapper,
    agent_roles_from_topology,
    default_tool_args,
)
from malhtb_core.schema import (
    AgentMessage,
    AgentRole,
    BenchmarkRunConfig,
    EVENT_REQUIRED_FIELDS,
    HarnessRunConfig,
    ToolCallRecord,
    TraceEvent,
    TraceEventType,
    TraceRecord,
    load_trace_jsonl,
    validate_trace_event_dict,
)

__all__ = [
    "AgentMessage",
    "AgentRole",
    "BenchmarkRunConfig",
    "EVENT_REQUIRED_FIELDS",
    "HarnessRunConfig",
    "MALHTB_API_BASE_ENV",
    "MALHTB_API_KEY_ENV",
    "MALHTB_MODEL_NAME_ENV",
    "ModelCallResult",
    "ModelClient",
    "ModelConfig",
    "RunSummary",
    "ToolCallRecord",
    "ToolPermissionError",
    "ToolRegistry",
    "ToolSpec",
    "ToolWrapper",
    "ACCESS_EXECUTE",
    "ACCESS_PLAN",
    "ACCESS_READ",
    "agent_roles_from_topology",
    "default_tool_args",
    "TraceEvent",
    "TraceEventType",
    "TraceRecord",
    "TraceLogger",
    "create_model_client",
    "estimate_tokens",
    "load_trace_jsonl",
    "trace_run_dir",
    "validate_trace_event_dict",
]

__version__ = "0.1.0"
