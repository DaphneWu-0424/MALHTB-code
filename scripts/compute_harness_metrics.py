#!/usr/bin/env python3
"""Compute harness smoke-test metrics and write CSV report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

from malhtb_core.metrics import (
    HARNESS_METRICS_CSV_FIELDS,
    compute_run_dir_metrics,
    metrics_to_csv_row,
)


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _parse_run_dir(trace_path: Path) -> dict[str, str]:
    run_dir = trace_path.parent
    parts = run_dir.parts
    if len(parts) < 6:
        return {
            "run_id": run_dir.name,
            "benchmark": "unknown",
            "harness": "unknown",
            "topology": "unknown",
            "task_id": "unknown",
        }
    return {
        "run_id": parts[-1],
        "task_id": parts[-2],
        "topology": parts[-3],
        "harness": parts[-4],
        "benchmark": parts[-5],
    }


def _load_run_records(results_dir: Path, batch_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    if batch_dir is not None:
        records: dict[str, dict[str, Any]] = {}
        all_runs_path = batch_dir / "all_runs.jsonl"
        if not all_runs_path.is_file():
            return records
        for line in all_runs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            trace_path = Path(str(record.get("trace_path", "")))
            if not trace_path.is_absolute():
                trace_path = MALHTB_ROOT / trace_path
            summary_path = Path(str(record.get("summary_path", "")))
            if not summary_path.is_absolute():
                summary_path = MALHTB_ROOT / summary_path
            records[trace_path.as_posix()] = {
                **record,
                "trace_path": str(trace_path),
                "summary_path": str(summary_path),
            }
        return records

    records: dict[str, dict[str, Any]] = {}

    for trace_path in sorted(results_dir.rglob("trace.jsonl")):
        meta = _parse_run_dir(trace_path)
        records[trace_path.as_posix()] = {
            **meta,
            "trace_path": str(trace_path),
            "summary_path": str(trace_path.parent / "summary.json"),
        }

    for all_runs_path in sorted(results_dir.rglob("all_runs.jsonl")):
        for line in all_runs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            trace_path = Path(str(record.get("trace_path", "")))
            if not trace_path.is_absolute():
                trace_path = MALHTB_ROOT / trace_path
            summary_path = Path(str(record.get("summary_path", "")))
            if not summary_path.is_absolute():
                summary_path = MALHTB_ROOT / summary_path
            records[trace_path.as_posix()] = {
                **record,
                "trace_path": str(trace_path),
                "summary_path": str(summary_path),
            }

    return records


def write_metrics_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HARNESS_METRICS_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(metrics_to_csv_row(row))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute harness metrics from trace artifacts.")
    parser.add_argument(
        "--results_dir",
        default="results/harness_eval",
        help="Root directory containing harness run artifacts",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="CSV output path (default: <results_dir>/harness_metrics.csv)",
    )
    parser.add_argument(
        "--batch_dir",
        default=None,
        help="If set, compute metrics only for runs in <batch_dir>/all_runs.jsonl",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional single trace.jsonl file or run directory (legacy mode)",
    )
    args = parser.parse_args()

    if args.path:
        target = _resolve_path(args.path)
        trace_path = target / "trace.jsonl" if target.is_dir() else target
        if not trace_path.is_file():
            print(f"Trace file not found: {trace_path}", file=sys.stderr)
            return 1
        metrics = compute_run_dir_metrics(trace_path, malhtb_root=MALHTB_ROOT)
        output_path = _resolve_path(args.output) if args.output else trace_path.parent / "harness_metrics.csv"
        write_metrics_csv([metrics], output_path)
        print(f"Wrote {output_path}")
        return 0

    results_dir = _resolve_path(args.results_dir)
    if not results_dir.is_dir():
        print(f"Results directory not found: {results_dir}", file=sys.stderr)
        return 1

    run_records = _load_run_records(
        results_dir,
        _resolve_path(args.batch_dir) if args.batch_dir else None,
    )
    if not run_records:
        print(f"No trace.jsonl files found under {results_dir}", file=sys.stderr)
        return 1

    metrics_rows: list[dict[str, Any]] = []
    for item in sorted(
        run_records.values(),
        key=lambda record: (
            record.get("benchmark", ""),
            record.get("harness", ""),
            record.get("topology", ""),
            record.get("task_id", ""),
            record.get("run_id", ""),
        ),
    ):
        trace_path = Path(str(item["trace_path"]))
        if not trace_path.is_file():
            continue
        summary_path = Path(str(item.get("summary_path", trace_path.parent / "summary.json")))
        metrics_rows.append(
            compute_run_dir_metrics(
                trace_path,
                summary_path=summary_path,
                run_record=item,
                malhtb_root=MALHTB_ROOT,
            )
        )

    output_path = _resolve_path(args.output) if args.output else results_dir / "harness_metrics.csv"
    write_metrics_csv(metrics_rows, output_path)
    print(f"Wrote {output_path} ({len(metrics_rows)} run(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
