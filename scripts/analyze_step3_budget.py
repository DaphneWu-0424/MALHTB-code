#!/usr/bin/env python3
"""Aggregate Step 3 budget-matched evidence tables."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

CORE_SETTINGS = [
    "single_agent_default",
    "single_agent_budget_matched",
    "PEC_default",
    "PEC_budget_matched",
]

METRIC_COLUMNS = [
    ("evaluator_pass_rate", "evaluator_success", "rate"),
    ("milestone_completion_rate", "milestone_completion_rate", "mean"),
    ("total_tokens", "total_tokens", "mean"),
    ("communication_tokens", "communication_tokens", "mean"),
    ("tool_calls", "tool_calls", "mean"),
    ("wall_clock_sec", "wall_time_sec", "mean"),
    ("handoff_success_rate", "handoff_success_rate", "mean"),
    ("redundant_work_ratio", "redundant_tool_call_ratio", "mean"),
    ("model_turns", "model_turns", "mean"),
    ("budget_exhausted_rate", "budget_exhausted", "rate"),
]


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _as_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _setting_id(row: dict[str, str]) -> str:
    explicit = row.get("setting_id")
    if explicit:
        return explicit
    topology = row.get("topology", "")
    profile = row.get("budget_profile", "default")
    if topology == "planner_executor_critic":
        return f"PEC_{profile}" if profile != "default" else "PEC_default"
    return f"{topology}_{profile}"


def _aggregate(rows: list[dict[str, str]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get(key, "all")].append(row)

    summary: dict[str, Any] = {}
    for group_key, group_rows in sorted(grouped.items()):
        entry: dict[str, Any] = {"runs": len(group_rows)}
        for label, field, mode in METRIC_COLUMNS:
            if mode == "rate":
                if field == "evaluator_success":
                    values = [_as_bool(row.get(field)) for row in group_rows]
                    entry[label] = round(sum(values) / len(values), 4) if values else None
                else:
                    values = [_as_bool(row.get(field)) for row in group_rows]
                    entry[label] = round(sum(values) / len(values), 4) if values else None
            else:
                values = [_as_float(row.get(field)) for row in group_rows]
                values = [value for value in values if value is not None]
                entry[label] = round(statistics.mean(values), 2) if values else None
        summary[group_key] = entry
    return summary


def _evidence_narrative(core_summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    sa_def = core_summary.get("single_agent_default", {})
    sa_bm = core_summary.get("single_agent_budget_matched", {})
    pec_def = core_summary.get("PEC_default", {})
    pec_bm = core_summary.get("PEC_budget_matched", {})

    if sa_def and pec_def:
        sa_pass = sa_def.get("evaluator_pass_rate")
        pec_pass = pec_def.get("evaluator_pass_rate")
        if sa_pass is not None and pec_pass is not None:
            if pec_pass > sa_pass:
                notes.append(
                    f"PEC_default pass ({pec_pass}) > single_agent_default ({sa_pass}); "
                    "check whether budget-matched settings preserve the gap."
                )
            else:
                notes.append(
                    f"PEC_default pass ({pec_pass}) does not exceed single_agent_default ({sa_pass})."
                )

    if pec_bm and sa_def:
        notes.append(
            "Budget fairness check: compare PEC_budget_matched vs single_agent_default "
            f"(pass {pec_bm.get('evaluator_pass_rate')} vs {sa_def.get('evaluator_pass_rate')}, "
            f"tokens {pec_bm.get('total_tokens')} vs {sa_def.get('total_tokens')})."
        )

    if sa_bm and pec_def:
        notes.append(
            "Token uplift check: compare single_agent_budget_matched vs PEC_default "
            f"(pass {sa_bm.get('evaluator_pass_rate')} vs {pec_def.get('evaluator_pass_rate')})."
        )

    if pec_bm and sa_bm:
        pec_handoff = pec_bm.get("handoff_success_rate")
        pec_redundant = pec_bm.get("redundant_work_ratio")
        if pec_handoff is not None:
            notes.append(f"PEC_budget_matched handoff success mean: {pec_handoff}.")
        if pec_redundant is not None:
            notes.append(f"PEC_budget_matched redundant work ratio mean: {pec_redundant}.")

    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Step 3 budget-matched harness runs.")
    parser.add_argument(
        "--metrics_csv",
        default=str(MALHTB_ROOT / "results" / "harness_eval" / "harness_metrics.csv"),
    )
    parser.add_argument("--output_dir", default=str(MALHTB_ROOT / "results" / "harness_eval"))
    parser.add_argument("--batch_dir", default=None, help="Optional batch directory for metadata")
    args = parser.parse_args()

    metrics_csv = _resolve_path(args.metrics_csv)
    output_dir = _resolve_path(args.output_dir)
    if not metrics_csv.is_file():
        print(f"Missing metrics CSV: {metrics_csv}", file=sys.stderr)
        return 1

    rows = list(csv.DictReader(metrics_csv.open(encoding="utf-8")))
    for row in rows:
        row["setting_id"] = _setting_id(row)

    core_rows = [row for row in rows if row["setting_id"] in CORE_SETTINGS]
    by_setting = _aggregate(core_rows, "setting_id")
    by_benchmark = _aggregate(core_rows, "benchmark")
    by_benchmark_setting: dict[str, Any] = {}
    for benchmark in sorted({row["benchmark"] for row in core_rows}):
        bench_rows = [row for row in core_rows if row["benchmark"] == benchmark]
        by_benchmark_setting[benchmark] = _aggregate(bench_rows, "setting_id")

    payload = {
        "metrics_csv": str(metrics_csv),
        "batch_dir": str(_resolve_path(args.batch_dir)) if args.batch_dir else None,
        "core_settings": CORE_SETTINGS,
        "by_setting": by_setting,
        "by_benchmark": by_benchmark,
        "by_benchmark_setting": by_benchmark_setting,
        "evidence_notes": _evidence_narrative(by_setting),
    }

    json_path = output_dir / "step3_budget_analysis.json"
    md_path = output_dir / "step3_budget_analysis.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Step 3 Budget-Matched Analysis",
        "",
        f"Source: `{metrics_csv}`",
        "",
        "## Core Four Settings",
        "",
        "| Setting | Runs | Pass | Milestone | Tokens | Comm Tokens | Tool Calls | Wall (s) | Handoff | Redundant | Turns | Budget Hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for setting_id in CORE_SETTINGS:
        item = by_setting.get(setting_id, {})
        lines.append(
            f"| {setting_id} | {item.get('runs', 0)} | "
            f"{item.get('evaluator_pass_rate', '')} | {item.get('milestone_completion_rate', '')} | "
            f"{item.get('total_tokens', '')} | {item.get('communication_tokens', '')} | "
            f"{item.get('tool_calls', '')} | {item.get('wall_clock_sec', '')} | "
            f"{item.get('handoff_success_rate', '')} | {item.get('redundant_work_ratio', '')} | "
            f"{item.get('model_turns', '')} | {item.get('budget_exhausted_rate', '')} |"
        )

    lines.extend(["", "## Evidence Notes", ""])
    for note in payload["evidence_notes"]:
        lines.append(f"- {note}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
