"""Runtime counters collected during a harness run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExecutionStats:
    total_tokens: int = 0
    communication_tokens: int = 0
    tool_calls: int = 0
    model_turns: int = 0
    permission_denials: int = 0
    permission_denials_expected: int = 0
    budget_exhausted: bool = False
    budget_profile: str = "default"
    setting_id: str | None = None
    error: str | None = None
