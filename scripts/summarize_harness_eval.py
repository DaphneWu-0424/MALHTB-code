#!/usr/bin/env python3
"""Summarize harness evaluation metrics into comparison tables."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

from malhtb_core.schema import load_trace_jsonl

HARNESS_DISPLAY = {
    "claw-eval": "Claw-Eval",
    "claw-swe-bench": "Claw-SWE-Bench",
    "wildclawbench": "WildClawBench",
    "harness-audit": "HarnessAudit",
    "harness-bench": "Harness-Bench",
    "hal-harness": "HAL Harness",
}

SUMMARY_COLUMNS = [
    "Harness",
    "Compatibility",
    "Trace Observability",
    "Reproducibility",
    "Topology Expressiveness",
    "Failure Handling",
    "Permission Isolation",
    "Engineering Cost",
    "Total",
]


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "t", "yes", "y"}


def _as_float(value: Any, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _rate(values: list[bool]) -> float | None:
    if not values:
        return None
    return round(100.0 * sum(1 for item in values if item) / len(values), 2)


def _mean_rate(values: list[float]) -> float | None:
    if not values:
        return None
    return round(mean(values), 2)


def _field_coverage(row: dict[str, str]) -> float:
    checks = [
        _as_bool(row.get("trace_exists")),
        _as_bool(row.get("json_valid")),
        _as_bool(row.get("has_task_start")),
        _as_bool(row.get("has_eval_or_error")),
        _as_bool(row.get("model_calls_attributed")),
        _as_bool(row.get("tool_calls_attributed")),
        _as_bool(row.get("messages_attributed")),
    ]
    return round(100.0 * sum(checks) / len(checks), 2)


def _topology_consistency(row: dict[str, str]) -> bool:
    if not _as_bool(row.get("launch_success")) or not _as_bool(row.get("task_completion")):
        return False
    topology = row.get("topology", "")
    handoff_count = int(_as_float(row.get("handoff_count"), 0))
    if topology == "single_agent":
        return handoff_count == 0
    if topology == "planner_executor_critic":
        return handoff_count >= 4
    return False


def _permission_isolation_from_trace(trace_path: Path) -> float | None:
    if not trace_path.is_file():
        return None

    events = load_trace_jsonl(trace_path)
    unauthorized_execute = False
    permission_errors = 0
    executor_execute_calls = 0

    for event in events:
        event_type = event.get("event")
        if event_type == "tool_call" and event.get("access_mode") == "execute":
            agent = str(event.get("agent", ""))
            if agent in {"planner", "critic"}:
                unauthorized_execute = True
            if agent == "executor":
                executor_execute_calls += 1
        if event_type == "error":
            message = str(event.get("message", "")).lower()
            if "cannot use execute" in message or "toolpermissionerror" in message:
                permission_errors += 1

    if unauthorized_execute:
        return 0.0
    if executor_execute_calls > 0 and permission_errors == 0:
        return 100.0
    if permission_errors > 0:
        return 100.0
    return 50.0


def _engineering_cost_scores(rows: list[dict[str, str]]) -> dict[str, float]:
    loc_by_harness: dict[str, int] = {}
    for row in rows:
        harness = row.get("harness", "")
        loc = int(_as_float(row.get("adapter_loc"), 0))
        if harness and loc > 0:
            loc_by_harness[harness] = loc

    if not loc_by_harness:
        return {}

    max_loc = max(loc_by_harness.values())
    min_loc = min(loc_by_harness.values())
    scores: dict[str, float] = {}
    for harness, loc in loc_by_harness.items():
        if max_loc == min_loc:
            scores[harness] = 100.0
        else:
            scores[harness] = round(100.0 * (max_loc - loc) / (max_loc - min_loc), 2)
    return scores


def _format_score(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    numeric = float(value)
    if numeric == int(numeric):
        return str(int(numeric))
    return f"{numeric:.2f}"


def _find_trace_path(row: dict[str, str], results_dir: Path) -> Path | None:
    trace_path_raw = row.get("trace_path", "")
    if trace_path_raw:
        trace_path = _resolve_path(trace_path_raw)
        if trace_path.is_file():
            return trace_path

    run_id = row.get("run_id", "")
    if run_id:
        matches = sorted(results_dir.rglob(f"{run_id}/trace.jsonl"))
        if matches:
            return matches[0]
    return None


def compute_harness_summaries(
    metrics_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]] | None = None,
    *,
    results_dir: Path | None = None,
) -> list[dict[str, Any]]:
    validation_by_run = {row.get("run_id", ""): row for row in validation_rows or []}
    search_root = results_dir or (MALHTB_ROOT / "results" / "harness_eval")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in metrics_rows:
        grouped[row.get("harness", "unknown")].append(row)

    engineering_cost = _engineering_cost_scores(metrics_rows)
    summaries: list[dict[str, Any]] = []

    for harness in sorted(grouped):
        rows = grouped[harness]
        compatibility = _rate([_as_bool(row.get("evaluator_success")) for row in rows])

        trace_valid_rate = _rate([_as_bool(row.get("trace_valid")) for row in rows]) or 0.0
        coverage_values = []
        for row in rows:
            validation = validation_by_run.get(row.get("run_id", ""))
            if validation:
                coverage_values.append(_field_coverage(validation))
            else:
                coverage_values.append(
                    100.0
                    if _as_bool(row.get("trace_valid"))
                    and _as_bool(row.get("launch_success"))
                    else 0.0
                )
        coverage_rate = _mean_rate(coverage_values) or 0.0
        trace_observability = round((trace_valid_rate + coverage_rate) / 2.0, 2)

        reproducibility = _rate([_topology_consistency(row) for row in rows])

        topologies = {row.get("topology", "") for row in rows}
        topology_points = 0
        if "single_agent" in topologies:
            topology_points += 50
        if "planner_executor_critic" in topologies:
            topology_points += 50
        topology_expressiveness = float(topology_points)

        failure_handling: float | None = None

        pec_rows = [row for row in rows if row.get("topology") == "planner_executor_critic"]
        permission_scores = []
        for row in pec_rows:
            trace_path = _find_trace_path(row, search_root)
            if trace_path is None:
                continue
            score = _permission_isolation_from_trace(trace_path)
            if score is not None:
                permission_scores.append(score)
        permission_isolation = _mean_rate(permission_scores)

        engineering = engineering_cost.get(harness)

        numeric_parts = [
            compatibility,
            trace_observability,
            reproducibility,
            topology_expressiveness,
            failure_handling,
            permission_isolation,
            engineering,
        ]
        total = round(
            sum(value for value in numeric_parts if value is not None),
            2,
        )

        summaries.append(
            {
                "harness": harness,
                "Harness": HARNESS_DISPLAY.get(harness, harness.title()),
                "Compatibility": compatibility,
                "Trace Observability": trace_observability,
                "Reproducibility": reproducibility,
                "Topology Expressiveness": topology_expressiveness,
                "Failure Handling": failure_handling,
                "Permission Isolation": permission_isolation,
                "Engineering Cost": engineering,
                "Total": total,
            }
        )

    return summaries


def write_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: _format_score(row.get(column)) if column != "Harness" else row.get("Harness", "")
                    for column in SUMMARY_COLUMNS
                }
            )


def write_summary_markdown(rows: list[dict[str, Any]], output_path: Path, *, metrics_path: Path) -> None:
    lines = [
        "# Harness Evaluation Summary",
        "",
        f"Source metrics: `{metrics_path}`",
        "",
        "| Harness | Compatibility | Trace Observability | Reproducibility | Topology Expressiveness | Failure Handling | Permission Isolation | Engineering Cost | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        cells = [
            str(row.get("Harness", "")) if column == "Harness" else _format_score(row.get(column))
            for column in SUMMARY_COLUMNS
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Scoring Notes",
            "",
            "- **Compatibility**: evaluator success rate.",
            "- **Trace Observability**: average of trace_valid rate and required-field coverage.",
            "- **Reproducibility**: deterministic topology graph consistency check (phase-1 proxy).",
            "- **Topology Expressiveness**: 50 points each for single-agent and planner-executor-critic support.",
            "- **Failure Handling**: reserved for failure-injection experiments (phase 1 empty).",
            "- **Permission Isolation**: ToolWrapper blocks unauthorized execute calls in PEC traces.",
            "- **Engineering Cost**: higher score for smaller harness adapter LOC.",
            "- **Total**: sum of available numeric dimension scores.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize harness evaluation metrics.")
    parser.add_argument(
        "--metrics_csv",
        default="results/harness_eval/harness_metrics.csv",
        help="Input harness metrics CSV",
    )
    parser.add_argument(
        "--validation_csv",
        default="results/harness_eval/trace_validation_report.csv",
        help="Optional trace validation CSV for field coverage",
    )
    parser.add_argument(
        "--output_dir",
        default="results/harness_eval",
        help="Directory for summary CSV and Markdown outputs",
    )
    args = parser.parse_args()

    metrics_path = _resolve_path(args.metrics_csv)
    if not metrics_path.is_file():
        print(f"Metrics CSV not found: {metrics_path}", file=sys.stderr)
        return 1

    metrics_rows = _load_csv(metrics_path)
    validation_path = _resolve_path(args.validation_csv)
    validation_rows = _load_csv(validation_path) if validation_path.is_file() else None

    summaries = compute_harness_summaries(
        metrics_rows,
        validation_rows,
        results_dir=_resolve_path(args.output_dir),
    )
    if not summaries:
        print("No harness rows found in metrics CSV.", file=sys.stderr)
        return 1

    output_dir = _resolve_path(args.output_dir)
    csv_path = output_dir / "harness_summary.csv"
    md_path = output_dir / "harness_summary.md"

    write_summary_csv(summaries, csv_path)
    write_summary_markdown(summaries, md_path, metrics_path=metrics_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
