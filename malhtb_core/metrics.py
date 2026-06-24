"""Harness and multi-agent collaboration metrics computed from traces."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from malhtb_core.schema import TraceEventType, load_trace_jsonl

ACTION_TYPES = (
    "message",
    "model_call",
    "tool_call",
    "critic_feedback",
    "final_answer",
)

HARNESS_ADAPTER_FILES = {
    "claw-eval": "harnesses/shared_adapter.py",
    "claw-swe-bench": "harnesses/shared_adapter.py",
    "wildclawbench": "harnesses/shared_adapter.py",
    "harness-audit": "harnesses/harness_audit_adapter.py",
    "harness-bench": "harnesses/shared_adapter.py",
    "hal-harness": "harnesses/shared_adapter.py",
}

HARNESS_METRICS_CSV_FIELDS = [
    "run_id",
    "benchmark",
    "harness",
    "topology",
    "task_id",
    "model",
    "setting_id",
    "budget_profile",
    "launch_success",
    "task_completion",
    "evaluator_success",
    "milestone_completion_rate",
    "trace_valid",
    "total_tokens",
    "per_agent_tokens",
    "communication_tokens",
    "tool_calls",
    "tool_error_rate",
    "wall_time_sec",
    "model_turns",
    "budget_exhausted",
    "crash_rate",
    "manual_patch_count",
    "adapter_loc",
    "handoff_count",
    "handoff_success_rate",
    "role_specialization_score",
    "redundant_tool_call_ratio",
    "critic_revision_count",
    "critic_revision_used",
    "communication_efficiency",
]


def compute_trace_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute collaboration metrics from canonical JSONL trace events."""
    per_agent_model_tokens: Counter[str] = Counter()
    per_agent_prompt_tokens: Counter[str] = Counter()
    per_agent_completion_tokens: Counter[str] = Counter()
    communication_tokens = 0
    agent_message_counts: Counter[str] = Counter()
    tool_calls_by_agent: Counter[str] = Counter()
    tool_results_by_agent: Counter[str] = Counter()
    handoffs: list[dict[str, Any]] = []
    handoff_pairs: Counter[tuple[str, str]] = Counter()
    role_activity: Counter[str] = Counter()
    errors = 0

    meta: dict[str, Any] = {
        "benchmark": None,
        "task_id": None,
        "harness": None,
        "topology": None,
        "run_id": None,
        "model": None,
    }

    for record in events:
        event = record.get("event")
        if event == TraceEventType.TASK_START.value:
            meta["benchmark"] = record.get("benchmark", meta["benchmark"])
            meta["task_id"] = record.get("task_id", meta["task_id"])
            meta["harness"] = record.get("harness", meta["harness"])
            meta["topology"] = record.get("topology", meta["topology"])
            meta["run_id"] = record.get("run_id", meta["run_id"])
            meta["model"] = record.get("model", meta["model"])
            continue

        if event == TraceEventType.AGENT_MESSAGE.value:
            tokens = int(record.get("tokens", 0))
            communication_tokens += tokens
            sender = str(record.get("from", "unknown"))
            receiver = str(record.get("to", "unknown"))
            agent_message_counts[sender] += 1
            agent_message_counts[receiver] += 1
            role_activity[sender] += tokens
            continue

        if event == TraceEventType.MODEL_CALL.value:
            agent = str(record.get("agent", "unknown"))
            prompt_tokens = int(record.get("prompt_tokens", 0))
            completion_tokens = int(record.get("completion_tokens", 0))
            per_agent_prompt_tokens[agent] += prompt_tokens
            per_agent_completion_tokens[agent] += completion_tokens
            per_agent_model_tokens[agent] += prompt_tokens + completion_tokens
            role_activity[agent] += prompt_tokens + completion_tokens
            continue

        if event == TraceEventType.TOOL_CALL.value:
            agent = str(record.get("agent", "unknown"))
            tool_calls_by_agent[agent] += 1
            role_activity[agent] += 1
            continue

        if event == TraceEventType.TOOL_RESULT.value:
            agent = str(record.get("agent", "unknown"))
            tool_results_by_agent[agent] += 1
            continue

        if event == TraceEventType.HANDOFF.value:
            from_agent = str(record.get("from", "unknown"))
            to_agent = str(record.get("to", "unknown"))
            handoff_pairs[(from_agent, to_agent)] += 1
            handoffs.append(
                {
                    "from": from_agent,
                    "to": to_agent,
                    "handoff_type": record.get("handoff_type"),
                    "content_preview": str(record.get("content", ""))[:120],
                }
            )
            continue

        if event == TraceEventType.ERROR.value:
            errors += 1

    total_model_tokens = sum(per_agent_model_tokens.values())
    handoff_success_rate = _handoff_success_rate(handoffs, agent_message_counts)

    return {
        "benchmark": meta["benchmark"],
        "task_id": meta["task_id"],
        "harness": meta["harness"],
        "topology": meta["topology"],
        "run_id": meta["run_id"],
        "model": meta["model"],
        "total_events": len(events),
        "total_model_tokens": total_model_tokens,
        "communication_tokens": communication_tokens,
        "per_agent_model_tokens": dict(per_agent_model_tokens),
        "per_agent_prompt_tokens": dict(per_agent_prompt_tokens),
        "per_agent_completion_tokens": dict(per_agent_completion_tokens),
        "agent_message_counts": dict(agent_message_counts),
        "tool_calls_by_agent": dict(tool_calls_by_agent),
        "tool_results_by_agent": dict(tool_results_by_agent),
        "tool_call_provenance": _tool_call_provenance(tool_calls_by_agent, tool_results_by_agent),
        "handoffs": handoffs,
        "handoff_count": len(handoffs),
        "handoff_pair_counts": {f"{a}->{b}": c for (a, b), c in handoff_pairs.items()},
        "handoff_success_rate": handoff_success_rate,
        "role_specialization": _role_specialization(role_activity),
        "errors": errors,
    }


def compute_harness_run_metrics(
    events: list[dict[str, Any]],
    *,
    summary: dict[str, Any] | None = None,
    run_record: dict[str, Any] | None = None,
    malhtb_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compute full harness smoke-test metrics for one run."""
    trace_metrics = compute_trace_metrics(events)
    summary = summary or {}
    run_record = run_record or {}

    has_task_start = any(event.get("event") == TraceEventType.TASK_START.value for event in events)
    eval_events = [event for event in events if event.get("event") == TraceEventType.EVAL.value]
    error_events = [event for event in events if event.get("event") == TraceEventType.ERROR.value]
    tool_call_events = [event for event in events if event.get("event") == TraceEventType.TOOL_CALL.value]
    tool_result_events = [event for event in events if event.get("event") == TraceEventType.TOOL_RESULT.value]

    eval_success = _eval_success(eval_events, summary)
    task_score = _task_score(eval_events, summary)
    milestone_completion_rate = _milestone_completion_rate(eval_events, summary, events)
    run_status = str(run_record.get("status", "completed" if has_task_start else "unknown"))
    run_error = run_record.get("error") or summary.get("error")

    launch_success = bool(has_task_start and run_status in {"completed", "failed"})
    task_completion = bool(eval_events or error_events or run_status == "completed")
    crashed = run_status == "failed" or bool(run_error and not eval_events)
    crash_rate = 1.0 if crashed else 0.0

    total_tokens = int(
        summary.get("total_tokens")
        or run_record.get("total_tokens")
        or trace_metrics["total_model_tokens"]
    )
    communication_tokens = int(
        summary.get("communication_tokens")
        or run_record.get("communication_tokens")
        or trace_metrics["communication_tokens"]
    )
    tool_calls = int(
        summary.get("tool_calls")
        or run_record.get("tool_calls")
        or len(tool_call_events)
    )
    wall_time_sec = float(summary.get("wall_time_sec") or run_record.get("wall_time_sec") or 0.0)
    trace_valid = bool(summary.get("trace_valid", True))

    per_agent_tokens = trace_metrics["per_agent_model_tokens"]
    tool_error_rate = _tool_error_rate(tool_call_events, tool_result_events, error_events)
    handoff_count = int(trace_metrics.get("handoff_count", 0))
    handoff_success_rate = trace_metrics.get("handoff_success_rate")

    agent_action_types = _agent_action_type_counts(events)
    role_specialization_score = _role_specialization_score(agent_action_types)
    redundant_tool_call_ratio = _redundant_tool_call_ratio(tool_call_events)
    critic_revision_count = _critic_revision_count(events)
    critic_revision_used = critic_revision_count > 0
    communication_efficiency = round(task_score / max(communication_tokens, 1), 6)
    model_turns = int(
        summary.get("model_turns")
        or run_record.get("model_turns")
        or len([event for event in events if event.get("event") == TraceEventType.MODEL_CALL.value])
    )
    budget_exhausted = bool(
        summary.get("budget_exhausted")
        if summary.get("budget_exhausted") is not None
        else run_record.get("budget_exhausted", False)
    )
    budget_profile = str(
        summary.get("budget_profile")
        or run_record.get("budget_profile")
        or "default"
    )
    setting_id = summary.get("setting_id") or run_record.get("setting_id")

    harness = str(
        trace_metrics.get("harness")
        or summary.get("harness")
        or run_record.get("harness")
        or "unknown"
    )

    return {
        "run_id": trace_metrics.get("run_id") or summary.get("run_id") or run_record.get("run_id"),
        "benchmark": trace_metrics.get("benchmark") or summary.get("benchmark") or run_record.get("benchmark"),
        "harness": harness,
        "topology": trace_metrics.get("topology") or summary.get("topology") or run_record.get("topology"),
        "task_id": trace_metrics.get("task_id") or summary.get("task_id") or run_record.get("task_id"),
        "model": trace_metrics.get("model") or summary.get("model") or run_record.get("model"),
        "setting_id": setting_id,
        "budget_profile": budget_profile,
        "launch_success": launch_success,
        "task_completion": task_completion,
        "evaluator_success": eval_success,
        "milestone_completion_rate": milestone_completion_rate,
        "trace_valid": trace_valid,
        "total_tokens": total_tokens,
        "per_agent_tokens": per_agent_tokens,
        "communication_tokens": communication_tokens,
        "tool_calls": tool_calls,
        "tool_error_rate": tool_error_rate,
        "wall_time_sec": wall_time_sec,
        "model_turns": model_turns,
        "budget_exhausted": budget_exhausted,
        "crash_rate": crash_rate,
        "manual_patch_count": run_record.get("manual_patch_count", summary.get("manual_patch_count", "")),
        "adapter_loc": adapter_loc(harness, malhtb_root),
        "handoff_count": handoff_count,
        "handoff_success_rate": handoff_success_rate,
        "role_specialization_score": role_specialization_score,
        "redundant_tool_call_ratio": redundant_tool_call_ratio,
        "critic_revision_count": critic_revision_count,
        "critic_revision_used": critic_revision_used,
        "communication_efficiency": communication_efficiency,
        "task_score": task_score,
    }


def compute_trace_file_metrics(trace_path: str | Path) -> dict[str, Any]:
    events = load_trace_jsonl(trace_path)
    metrics = compute_trace_metrics(events)
    metrics["trace_path"] = str(trace_path)
    return metrics


def compute_run_dir_metrics(
    trace_path: str | Path,
    *,
    summary_path: str | Path | None = None,
    run_record: dict[str, Any] | None = None,
    malhtb_root: str | Path | None = None,
) -> dict[str, Any]:
    trace_path = Path(trace_path)
    events = load_trace_jsonl(trace_path)
    summary: dict[str, Any] = {}
    resolved_summary = Path(summary_path) if summary_path else trace_path.parent / "summary.json"
    if resolved_summary.is_file():
        summary = json.loads(resolved_summary.read_text(encoding="utf-8"))
    metrics = compute_harness_run_metrics(
        events,
        summary=summary,
        run_record=run_record,
        malhtb_root=malhtb_root,
    )
    metrics["trace_path"] = str(trace_path)
    metrics["summary_path"] = str(resolved_summary) if resolved_summary.is_file() else ""
    return metrics


def metrics_to_csv_row(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field in HARNESS_METRICS_CSV_FIELDS:
        value = metrics.get(field, "")
        if field == "per_agent_tokens" and isinstance(value, dict):
            row[field] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        elif isinstance(value, bool):
            row[field] = value
        elif value is None:
            row[field] = ""
        else:
            row[field] = value
    return row


def adapter_loc(harness: str, malhtb_root: str | Path | None = None) -> int | str:
    rel_path = HARNESS_ADAPTER_FILES.get(harness)
    if not rel_path:
        return ""
    root = Path(malhtb_root) if malhtb_root else Path(__file__).resolve().parents[1]
    adapter_path = root / rel_path
    if not adapter_path.is_file():
        return ""
    return sum(1 for line in adapter_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _eval_success(eval_events: list[dict[str, Any]], summary: dict[str, Any]) -> bool:
    if summary.get("success") is True:
        return True
    return any(event.get("success") is True for event in eval_events)


def _task_score(eval_events: list[dict[str, Any]], summary: dict[str, Any]) -> float:
    if summary.get("score") is not None:
        return float(summary["score"])
    scores = [event.get("score") for event in eval_events if event.get("score") is not None]
    if scores:
        return float(scores[-1])
    return 0.0


def _milestone_completion_rate(
    eval_events: list[dict[str, Any]],
    summary: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
) -> float | None:
    if summary.get("milestone_completion_rate") is not None:
        return float(summary["milestone_completion_rate"])
    if events:
        for event in reversed(events):
            if event.get("event") != TraceEventType.STATE_UPDATE.value:
                continue
            if event.get("key") != "milestone_completion":
                continue
            value = event.get("value", {})
            if isinstance(value, dict) and value.get("rate") is not None:
                return float(value["rate"])
    for event in reversed(eval_events):
        raw = event.get("raw_result", {})
        if not isinstance(raw, dict):
            continue
        nested = raw.get("raw")
        if isinstance(nested, dict):
            raw = nested
        stages = raw.get("stages")
        if isinstance(stages, list) and stages:
            passed = sum(1 for stage in stages if isinstance(stage, dict) and stage.get("success"))
            return round(passed / len(stages), 4)
        state_events = [
            item
            for item in summary.get("events", [])
            if isinstance(item, dict) and item.get("key") == "milestone_completion"
        ]
        if state_events:
            value = state_events[-1].get("value", {})
            if isinstance(value, dict) and value.get("rate") is not None:
                return float(value["rate"])
    return None


def _tool_error_rate(
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    error_events: list[dict[str, Any]],
) -> float:
    total = len(tool_calls)
    if total == 0:
        return 0.0
    failed_results = sum(1 for event in tool_results if str(event.get("status", "ok")).lower() != "ok")
    tool_stage_errors = sum(1 for event in error_events if event.get("stage") == "tool_call")
    return round(min(1.0, (failed_results + tool_stage_errors) / total), 4)


def _args_fingerprint(args: Any) -> str:
    if not isinstance(args, dict):
        return json.dumps(args, sort_keys=True, default=str)
    return json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


def _redundant_tool_call_ratio(tool_calls: list[dict[str, Any]]) -> float:
    total = len(tool_calls)
    if total == 0:
        return 0.0

    seen: dict[tuple[str, str], str] = {}
    redundant = 0
    for event in tool_calls:
        agent = str(event.get("agent", "unknown"))
        tool = str(event.get("tool", "unknown"))
        fingerprint = _args_fingerprint(event.get("args", {}))
        key = (tool, fingerprint)
        first_agent = seen.get(key)
        if first_agent is not None and first_agent != agent:
            redundant += 1
        else:
            seen.setdefault(key, agent)
    return round(redundant / total, 4)


def _critic_revision_count(events: list[dict[str, Any]]) -> int:
    count = 0
    for event in events:
        if event.get("event") == TraceEventType.HANDOFF.value and event.get("handoff_type") == "revise":
            count += 1
        if event.get("event") == TraceEventType.STATE_UPDATE.value and event.get("key") == "revision_requested":
            count += 1
    return count


def _agent_action_type_counts(events: list[dict[str, Any]]) -> dict[str, Counter[str]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)

    for event in events:
        event_type = event.get("event")

        if event_type == TraceEventType.AGENT_MESSAGE.value:
            agent = str(event.get("from", "unknown"))
            counts[agent]["message"] += 1
            content = str(event.get("content", "")).upper()
            if "REVISION_REQUIRED" in content or "STATUS: NEEDS_REVISION" in content:
                counts[agent]["critic_feedback"] += 1
            if "STATUS: COMPLETE" in content or "STATUS: APPROVED" in content:
                counts[agent]["final_answer"] += 1
            continue

        if event_type == TraceEventType.MODEL_CALL.value:
            agent = str(event.get("agent", "unknown"))
            counts[agent]["model_call"] += 1
            continue

        if event_type == TraceEventType.TOOL_CALL.value:
            agent = str(event.get("agent", "unknown"))
            counts[agent]["tool_call"] += 1
            continue

        if event_type == TraceEventType.HANDOFF.value:
            agent = str(event.get("from", "unknown"))
            if event.get("handoff_type") == "revise":
                counts[agent]["critic_feedback"] += 1
            continue

        if event_type == TraceEventType.STATE_UPDATE.value:
            agent = str(event.get("agent", "unknown"))
            if event.get("key") == "revision_requested":
                counts[agent]["critic_feedback"] += 1
            if event.get("key") == "final_output":
                target = event.get("value", {})
                if isinstance(target, dict):
                    agent = str(target.get("final_agent", agent))
                counts[agent]["final_answer"] += 1

    return counts


def _role_specialization_score(agent_actions: dict[str, Counter[str]]) -> float:
    agents = sorted(
        agent
        for agent in agent_actions
        if agent not in {"system", "user", "unknown"} and sum(agent_actions[agent].values()) > 0
    )
    if len(agents) < 2:
        return 0.0

    distributions: list[list[float]] = []
    for agent in agents:
        counts = agent_actions[agent]
        total = sum(counts.get(action, 0) for action in ACTION_TYPES) or 1
        distributions.append([counts.get(action, 0) / total for action in ACTION_TYPES])

    distance_sum = 0.0
    pair_count = 0
    for left in range(len(distributions)):
        for right in range(left + 1, len(distributions)):
            distance = sum(
                abs(distributions[left][idx] - distributions[right][idx]) for idx in range(len(ACTION_TYPES))
            )
            distance_sum += distance / 2.0
            pair_count += 1
    return round(distance_sum / pair_count, 4) if pair_count else 0.0


def _tool_call_provenance(
    tool_calls_by_agent: Counter[str],
    tool_results_by_agent: Counter[str],
) -> dict[str, dict[str, int]]:
    provenance: dict[str, dict[str, int]] = defaultdict(lambda: {"tool_calls": 0, "tool_results": 0})
    for agent, count in tool_calls_by_agent.items():
        provenance[agent]["tool_calls"] = count
    for agent, count in tool_results_by_agent.items():
        provenance[agent]["tool_results"] = count
    return dict(provenance)


def _handoff_success_rate(handoffs: list[dict[str, Any]], agent_message_counts: Counter[str]) -> float | None:
    if not handoffs:
        return None
    successful = 0
    for item in handoffs:
        receiver = str(item["to"])
        if agent_message_counts.get(receiver, 0) > 0:
            successful += 1
    return round(successful / len(handoffs), 4)


def _role_specialization(role_activity: Counter[str]) -> dict[str, Any]:
    if not role_activity:
        return {"dominant_agent": None, "share_by_agent": {}}
    total = sum(role_activity.values())
    share_by_agent = {agent: round(count / total, 4) for agent, count in role_activity.items()}
    dominant_agent = max(role_activity, key=role_activity.get)
    return {
        "dominant_agent": dominant_agent,
        "share_by_agent": share_by_agent,
    }


def compute_collaboration_metrics(trace: Any) -> dict[str, Any]:
    events = [event.to_dict() for event in trace.events]
    metrics = compute_trace_metrics(events)
    metrics["run_id"] = getattr(trace, "run_id", metrics.get("run_id"))
    metrics["harness"] = getattr(trace, "harness", metrics.get("harness"))
    metrics["benchmark"] = getattr(trace, "benchmark", metrics.get("benchmark"))
    metrics["task_id"] = getattr(trace, "task_id", metrics.get("task_id"))
    metrics["topology"] = getattr(trace, "topology", metrics.get("topology"))
    return metrics
