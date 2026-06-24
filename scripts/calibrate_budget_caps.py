#!/usr/bin/env python3
"""Derive budget-matched token/turn caps from a prior harness eval batch."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _median(values: list[int]) -> int | None:
    if not values:
        return None
    return int(round(statistics.median(values)))


def _default_turns(topology: str) -> int:
    if topology == "single_agent":
        return 1
    if topology == "planner_executor":
        return 2
    if topology == "planner_executor_critic":
        return 3
    return 1


def _enrich_turns_from_traces(rows: list[dict[str, str]]) -> None:
    """Backfill model_turns from trace.jsonl or topology defaults."""
    from malhtb_core.schema import TraceEventType, load_trace_jsonl

    for row in rows:
        if row.get("model_turns") not in (None, "", "0"):
            continue
        trace_path = row.get("trace_path")
        path = Path(trace_path) if trace_path else None
        if path and not path.is_file() and trace_path:
            path = MALHTB_ROOT / trace_path
        if path and path.is_file():
            events = load_trace_jsonl(path)
            turns = sum(1 for event in events if event.get("event") == TraceEventType.MODEL_CALL.value)
            if turns:
                row["model_turns"] = str(turns)
                continue
        row["model_turns"] = str(_default_turns(str(row.get("topology", ""))))


def _load_rows(batch_dir: Path | None, metrics_csv: Path | None, harness: str) -> list[dict[str, str]]:
    if metrics_csv and metrics_csv.is_file():
        rows = [row for row in csv.DictReader(metrics_csv.open(encoding="utf-8")) if row.get("harness") == harness]
        if rows and not any(row.get("model_turns") for row in rows):
            _enrich_turns_from_traces(rows)
        return rows

    if batch_dir is None:
        raise ValueError("Provide --batch_dir or --metrics_csv")

    all_runs = batch_dir / "all_runs.jsonl"
    if not all_runs.is_file():
        raise FileNotFoundError(f"Missing {all_runs}")

    rows: list[dict[str, str]] = []
    for line in all_runs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("harness") != harness:
            continue
        rows.append(
            {
                "benchmark": str(record.get("benchmark", "")),
                "topology": str(record.get("topology", "")),
                "total_tokens": str(record.get("total_tokens", 0)),
                "model_turns": str(record.get("model_turns", 0)),
            }
        )
    return rows


def calibrate(rows: list[dict[str, str]]) -> dict[str, Any]:
    sa_tokens: list[int] = []
    pec_tokens: list[int] = []
    sa_turns: list[int] = []
    pec_turns: list[int] = []
    per_benchmark: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {
            "single_agent_default_median_tokens": [],
            "pec_default_median_tokens": [],
            "single_agent_default_median_turns": [],
            "pec_default_median_turns": [],
        }
    )

    for row in rows:
        benchmark = row["benchmark"]
        topology = row["topology"]
        tokens = int(float(row.get("total_tokens") or 0))
        turns = int(float(row.get("model_turns") or 0)) or _default_turns(topology)
        if topology == "single_agent":
            sa_tokens.append(tokens)
            sa_turns.append(turns)
            per_benchmark[benchmark]["single_agent_default_median_tokens"].append(tokens)
            per_benchmark[benchmark]["single_agent_default_median_turns"].append(turns)
        elif topology == "planner_executor_critic":
            pec_tokens.append(tokens)
            pec_turns.append(turns)
            per_benchmark[benchmark]["pec_default_median_tokens"].append(tokens)
            per_benchmark[benchmark]["pec_default_median_turns"].append(turns)

    calibration: dict[str, Any] = {
        "source_batch": "derived",
        "harness": "claw-eval",
        "global": {
            "single_agent_default_median_tokens": _median(sa_tokens),
            "pec_default_median_tokens": _median(pec_tokens),
            "single_agent_default_median_turns": _median(sa_turns),
            "pec_default_median_turns": _median(pec_turns),
        },
        "per_benchmark": {},
    }

    for benchmark, buckets in sorted(per_benchmark.items()):
        calibration["per_benchmark"][benchmark] = {
            key: _median(values)
            for key, values in buckets.items()
            if values
        }

    return {"budget_calibration": calibration}


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate budget caps from harness metrics.")
    parser.add_argument("--batch_dir", default=None, help="Prior harness eval batch directory")
    parser.add_argument("--metrics_csv", default=None, help="Optional harness_metrics.csv path")
    parser.add_argument("--harness", default="claw-eval", help="Harness name to calibrate from")
    parser.add_argument(
        "--output",
        default=str(MALHTB_ROOT / "configs" / "budget_calibration.yaml"),
        help="Output YAML path",
    )
    args = parser.parse_args()

    batch_dir = _resolve_path(args.batch_dir) if args.batch_dir else None
    metrics_csv = _resolve_path(args.metrics_csv) if args.metrics_csv else None
    rows = _load_rows(batch_dir, metrics_csv, args.harness)
    if not rows:
        print("No rows found for calibration.", file=sys.stderr)
        return 1

    payload = calibrate(rows)
    if batch_dir is not None:
        payload["budget_calibration"]["source_batch"] = batch_dir.name

    output_path = _resolve_path(args.output)
    output_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Wrote {output_path}")
    print(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
