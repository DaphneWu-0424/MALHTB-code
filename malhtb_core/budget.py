"""Run-level token and turn budgets for budget-matched harness experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MALHTB_ROOT = Path(__file__).resolve().parents[1]


class BudgetExhausted(Exception):
    """Raised when a run exceeds its configured token or turn budget."""

    def __init__(self, reason: str, *, tokens_used: int = 0, turns_used: int = 0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.tokens_used = tokens_used
        self.turns_used = turns_used


@dataclass
class RunBudget:
    """Tracks and enforces per-run model-call budgets."""

    profile: str = "default"
    setting_id: str | None = None
    max_total_tokens: int | None = None
    max_model_turns: int | None = None
    model_turns: int = 0
    exhausted: bool = False
    exhaustion_reason: str | None = None
    calibration_source: str | None = None
    limits: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.profile != "default" or self.max_total_tokens is not None or self.max_model_turns is not None

    def check_before_turn(self, *, tokens_used: int) -> None:
        if self.exhausted:
            raise BudgetExhausted(
                self.exhaustion_reason or "budget already exhausted",
                tokens_used=tokens_used,
                turns_used=self.model_turns,
            )
        if self.max_total_tokens is not None and tokens_used >= self.max_total_tokens:
            self._mark_exhausted(
                f"total_tokens {tokens_used} >= cap {self.max_total_tokens}",
                tokens_used=tokens_used,
            )
            raise BudgetExhausted(self.exhaustion_reason, tokens_used=tokens_used, turns_used=self.model_turns)
        if self.max_model_turns is not None and self.model_turns >= self.max_model_turns:
            self._mark_exhausted(
                f"model_turns {self.model_turns} >= cap {self.max_model_turns}",
                tokens_used=tokens_used,
            )
            raise BudgetExhausted(self.exhaustion_reason, tokens_used=tokens_used, turns_used=self.model_turns)

    def record_turn(self) -> None:
        self.model_turns += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "setting_id": self.setting_id,
            "max_total_tokens": self.max_total_tokens,
            "max_model_turns": self.max_model_turns,
            "model_turns": self.model_turns,
            "exhausted": self.exhausted,
            "exhaustion_reason": self.exhaustion_reason,
            "calibration_source": self.calibration_source,
            "limits": self.limits,
        }

    def _mark_exhausted(self, reason: str, *, tokens_used: int) -> None:
        self.exhausted = True
        self.exhaustion_reason = reason


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def load_budget_calibration(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    resolved = _resolve_path(path)
    if not resolved.is_file():
        return {}
    data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    return data.get("budget_calibration", data)


def _median(values: list[int | float]) -> int | None:
    if not values:
        return None
    ordered = sorted(int(v) for v in values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return int(round((ordered[mid - 1] + ordered[mid]) / 2))


def resolve_run_budget(
    *,
    benchmark: str,
    topology: str,
    budget_profile: str,
    setting_id: str | None,
    calibration: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
) -> RunBudget:
    """Resolve token/turn caps for one run from calibration + explicit overrides."""
    overrides = overrides or {}
    if overrides.get("max_total_tokens") is not None or overrides.get("max_model_turns") is not None:
        return RunBudget(
            profile=budget_profile,
            setting_id=setting_id,
            max_total_tokens=_optional_int(overrides.get("max_total_tokens")),
            max_model_turns=_optional_int(overrides.get("max_model_turns")),
            calibration_source="override",
            limits=dict(overrides),
        )

    if budget_profile == "default":
        return RunBudget(profile="default", setting_id=setting_id)

    calibration = calibration or {}
    per_benchmark = calibration.get("per_benchmark", {}).get(benchmark, {})
    global_stats = calibration.get("global", {})

    if topology == "single_agent" and budget_profile == "budget_matched":
        max_tokens = _optional_int(
            per_benchmark.get("pec_default_median_tokens")
            or global_stats.get("pec_default_median_tokens")
        )
        max_turns = _optional_int(
            per_benchmark.get("pec_default_median_turns")
            or global_stats.get("pec_default_median_turns")
            or 3
        )
    elif topology in {"planner_executor_critic", "planner_executor"} and budget_profile == "budget_matched":
        pec_bm = calibration.get("pec_budget_matched", {})
        token_stat = str(pec_bm.get("token_cap_stat") or "median")
        if token_stat == "p75":
            max_tokens = _optional_int(
                per_benchmark.get("single_agent_default_p75_tokens")
                or global_stats.get("single_agent_default_p75_tokens")
            )
        else:
            max_tokens = _optional_int(
                per_benchmark.get("single_agent_default_median_tokens")
                or global_stats.get("single_agent_default_median_tokens")
            )
        headroom = float(pec_bm.get("token_headroom_factor", 1.0))
        if max_tokens is not None and headroom != 1.0:
            max_tokens = int(round(max_tokens * headroom))

        min_turns_by_topo = pec_bm.get("min_model_turns") or {}
        topo_min = _optional_int(min_turns_by_topo.get(topology))
        if topo_min is None:
            topo_min = 3 if topology == "planner_executor_critic" else 2
        max_turns = topo_min
    else:
        max_tokens = _optional_int(per_benchmark.get("max_total_tokens") or global_stats.get("max_total_tokens"))
        max_turns = _optional_int(per_benchmark.get("max_model_turns") or global_stats.get("max_model_turns"))

    return RunBudget(
        profile=budget_profile,
        setting_id=setting_id,
        max_total_tokens=max_tokens,
        max_model_turns=max_turns,
        calibration_source=str(calibration.get("source_batch") or calibration.get("source") or "calibration"),
        limits={
            "benchmark": benchmark,
            "topology": topology,
            "max_total_tokens": max_tokens,
            "max_model_turns": max_turns,
        },
    )


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)
