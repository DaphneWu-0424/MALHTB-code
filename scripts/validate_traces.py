#!/usr/bin/env python3
"""Validate harness trace artifacts and emit a CSV report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

from malhtb_core.schema import validate_trace_event_dict

SUMMARY_REQUIRED_KEYS = {
    "run_id",
    "benchmark",
    "task_id",
    "harness",
    "topology",
    "model",
    "success",
    "score",
    "total_tokens",
    "communication_tokens",
    "tool_calls",
    "wall_time_sec",
    "trace_valid",
    "error",
}

CSV_FIELDS = [
    "run_id",
    "benchmark",
    "harness",
    "topology",
    "task_id",
    "trace_exists",
    "json_valid",
    "has_task_start",
    "has_eval_or_error",
    "model_calls_attributed",
    "tool_calls_attributed",
    "messages_attributed",
    "trace_valid",
    "missing_fields",
]


@dataclass
class RunTarget:
    run_id: str
    benchmark: str
    harness: str
    topology: str
    task_id: str
    trace_path: Path
    summary_path: Path


@dataclass
class RunValidation:
    run_id: str
    benchmark: str
    harness: str
    topology: str
    task_id: str
    trace_exists: bool = False
    json_valid: bool = False
    has_task_start: bool = False
    has_eval_or_error: bool = False
    model_calls_attributed: bool = True
    tool_calls_attributed: bool = True
    messages_attributed: bool = True
    trace_valid: bool = False
    missing_fields: list[str] = field(default_factory=list)

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "benchmark": self.benchmark,
            "harness": self.harness,
            "topology": self.topology,
            "task_id": self.task_id,
            "trace_exists": self.trace_exists,
            "json_valid": self.json_valid,
            "has_task_start": self.has_task_start,
            "has_eval_or_error": self.has_eval_or_error,
            "model_calls_attributed": self.model_calls_attributed,
            "tool_calls_attributed": self.tool_calls_attributed,
            "messages_attributed": self.messages_attributed,
            "trace_valid": self.trace_valid,
            "missing_fields": "; ".join(self.missing_fields),
        }


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _parse_run_dir(trace_path: Path) -> RunTarget | None:
    if trace_path.name != "trace.jsonl":
        return None
    run_dir = trace_path.parent
    parts = run_dir.parts
    if len(parts) < 6:
        return None
    run_id = parts[-1]
    task_id = parts[-2]
    topology = parts[-3]
    harness = parts[-4]
    benchmark = parts[-5]
    return RunTarget(
        run_id=run_id,
        benchmark=benchmark,
        harness=harness,
        topology=topology,
        task_id=task_id,
        trace_path=trace_path,
        summary_path=run_dir / "summary.json",
    )


def _load_all_run_targets(results_dir: Path, batch_dir: Path | None = None) -> dict[str, RunTarget]:
    if batch_dir is not None:
        return _load_batch_run_targets(batch_dir)

    targets: dict[str, RunTarget] = {}

    for trace_path in sorted(results_dir.rglob("trace.jsonl")):
        target = _parse_run_dir(trace_path)
        if target is None:
            continue
        targets[target.trace_path.as_posix()] = target

    for all_runs_path in sorted(results_dir.rglob("all_runs.jsonl")):
        for line_no, line in enumerate(all_runs_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            trace_path = Path(str(record.get("trace_path", "")))
            summary_path = Path(str(record.get("summary_path", "")))
            if not trace_path.is_absolute():
                trace_path = MALHTB_ROOT / trace_path
            if not summary_path.is_absolute():
                summary_path = MALHTB_ROOT / summary_path
            target = RunTarget(
                run_id=str(record.get("run_id", trace_path.parent.name)),
                benchmark=str(record.get("benchmark", "unknown")),
                harness=str(record.get("harness", "unknown")),
                topology=str(record.get("topology", "unknown")),
                task_id=str(record.get("task_id", "unknown")),
                trace_path=trace_path,
                summary_path=summary_path if summary_path.name == "summary.json" else trace_path.parent / "summary.json",
            )
            targets[target.trace_path.as_posix()] = target

    return targets


def _load_batch_run_targets(batch_dir: Path) -> dict[str, RunTarget]:
    targets: dict[str, RunTarget] = {}
    all_runs_path = batch_dir / "all_runs.jsonl"
    if not all_runs_path.is_file():
        return targets

    for line in all_runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        trace_path = Path(str(record.get("trace_path", "")))
        summary_path = Path(str(record.get("summary_path", "")))
        if not trace_path.is_absolute():
            trace_path = MALHTB_ROOT / trace_path
        if not summary_path.is_absolute():
            summary_path = MALHTB_ROOT / summary_path
        target = RunTarget(
            run_id=str(record.get("run_id", trace_path.parent.name)),
            benchmark=str(record.get("benchmark", "unknown")),
            harness=str(record.get("harness", "unknown")),
            topology=str(record.get("topology", "unknown")),
            task_id=str(record.get("task_id", "unknown")),
            trace_path=trace_path,
            summary_path=summary_path if summary_path.name == "summary.json" else trace_path.parent / "summary.json",
        )
        targets[target.trace_path.as_posix()] = target
    return targets


def _non_empty(value: Any) -> bool:
    return bool(str(value or "").strip())


def _validate_summary_consistency(
    result: RunValidation,
    events: list[dict[str, Any]],
    summary_path: Path,
) -> None:
    if not summary_path.is_file():
        result.missing_fields.append("summary_missing")
        return

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        result.missing_fields.append(f"summary_invalid_json:{exc}")
        return

    missing_keys = sorted(SUMMARY_REQUIRED_KEYS - set(summary.keys()))
    if missing_keys:
        result.missing_fields.append(f"summary_missing_keys:{','.join(missing_keys)}")

    for key in ("run_id", "benchmark", "harness", "topology", "task_id"):
        summary_value = str(summary.get(key, ""))
        run_value = getattr(result, key)
        if summary_value and run_value and summary_value != run_value:
            result.missing_fields.append(f"summary_mismatch_{key}")

    task_start_events = [event for event in events if event.get("event") == "task_start"]
    if task_start_events:
        task_start = task_start_events[0]
        for key in ("run_id", "benchmark", "harness", "topology", "task_id"):
            trace_value = str(task_start.get(key, ""))
            summary_value = str(summary.get(key, ""))
            if trace_value and summary_value and trace_value != summary_value:
                result.missing_fields.append(f"trace_summary_mismatch_{key}")

    trace_tool_calls = sum(1 for event in events if event.get("event") == "tool_call")
    summary_tool_calls = summary.get("tool_calls")
    if summary_tool_calls is not None and int(summary_tool_calls) != trace_tool_calls:
        result.missing_fields.append(
            f"summary_tool_calls_mismatch:summary={summary_tool_calls},trace={trace_tool_calls}"
        )


def validate_run(target: RunTarget) -> RunValidation:
    result = RunValidation(
        run_id=target.run_id,
        benchmark=target.benchmark,
        harness=target.harness,
        topology=target.topology,
        task_id=target.task_id,
    )

    if not target.trace_path.is_file():
        result.missing_fields.append("trace_missing")
        return result

    result.trace_exists = True
    events: list[dict[str, Any]] = []
    result.json_valid = True

    for line_no, line in enumerate(target.trace_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            result.json_valid = False
            result.missing_fields.append(f"line_{line_no}_invalid_json:{exc}")
            continue

        events.append(record)
        schema_errors = validate_trace_event_dict(record)
        if schema_errors:
            result.json_valid = False
            for err in schema_errors:
                result.missing_fields.append(f"line_{line_no}:{err}")

    result.has_task_start = any(event.get("event") == "task_start" for event in events)
    if not result.has_task_start:
        result.missing_fields.append("missing_task_start")

    result.has_eval_or_error = any(event.get("event") in {"eval", "error"} for event in events)
    if not result.has_eval_or_error:
        result.missing_fields.append("missing_eval_or_error")

    model_calls = [event for event in events if event.get("event") == "model_call"]
    tool_calls = [event for event in events if event.get("event") == "tool_call"]
    messages = [event for event in events if event.get("event") == "agent_message"]

    unattributed_model_calls = [
        index for index, event in enumerate(model_calls, start=1) if not _non_empty(event.get("agent"))
    ]
    if unattributed_model_calls:
        result.model_calls_attributed = False
        result.missing_fields.append(f"model_call_missing_agent:{unattributed_model_calls}")

    unattributed_tool_calls = [
        index for index, event in enumerate(tool_calls, start=1) if not _non_empty(event.get("agent"))
    ]
    if unattributed_tool_calls:
        result.tool_calls_attributed = False
        result.missing_fields.append(f"tool_call_missing_agent:{unattributed_tool_calls}")

    unattributed_messages = []
    for index, event in enumerate(messages, start=1):
        if not _non_empty(event.get("from")):
            unattributed_messages.append(f"{index}:missing_from")
        elif not _non_empty(event.get("to")):
            unattributed_messages.append(f"{index}:missing_to")
        elif "content" not in event or event.get("content") is None:
            unattributed_messages.append(f"{index}:missing_content")
    if unattributed_messages:
        result.messages_attributed = False
        result.missing_fields.append(f"agent_message_incomplete:{unattributed_messages}")

    _validate_summary_consistency(result, events, target.summary_path)

    result.trace_valid = (
        result.trace_exists
        and result.json_valid
        and result.has_task_start
        and result.has_eval_or_error
        and result.model_calls_attributed
        and result.tool_calls_attributed
        and result.messages_attributed
        and not result.missing_fields
    )

    if target.summary_path.is_file():
        try:
            summary = json.loads(target.summary_path.read_text(encoding="utf-8"))
            summary_trace_valid = summary.get("trace_valid")
            if summary_trace_valid is not None and bool(summary_trace_valid) != result.trace_valid:
                result.missing_fields.append(
                    f"summary_trace_valid_mismatch:summary={summary_trace_valid},computed={result.trace_valid}"
                )
                result.trace_valid = False
        except json.JSONDecodeError:
            pass

    return result


def write_report(rows: list[RunValidation], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_csv_row())


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate harness trace artifacts.")
    parser.add_argument(
        "--results_dir",
        default=None,
        help="Root directory containing harness run artifacts",
    )
    parser.add_argument(
        "--batch_dir",
        default=None,
        help="If set, validate only runs listed in <batch_dir>/all_runs.jsonl",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="CSV report path (default: <results_dir>/trace_validation_report.csv)",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional trace file or directory (legacy mode without CSV report)",
    )
    args = parser.parse_args()

    if args.results_dir:
        results_dir = _resolve_path(args.results_dir)
        if not results_dir.is_dir():
            print(f"Results directory not found: {results_dir}", file=sys.stderr)
            return 1

        targets = _load_all_run_targets(
            results_dir,
            _resolve_path(args.batch_dir) if args.batch_dir else None,
        )
        if not targets:
            print(f"No trace.jsonl files found under {results_dir}", file=sys.stderr)
            return 1

        rows = [validate_run(target) for target in sorted(targets.values(), key=lambda item: (
            item.benchmark,
            item.harness,
            item.topology,
            item.task_id,
            item.run_id,
        ))]

        output_path = _resolve_path(args.output) if args.output else results_dir / "trace_validation_report.csv"
        write_report(rows, output_path)

        valid_count = sum(1 for row in rows if row.trace_valid)
        invalid_count = len(rows) - valid_count
        print(f"Validated {len(rows)} run(s): {valid_count} valid, {invalid_count} invalid")
        print(f"Wrote {output_path}")
        return 1 if invalid_count else 0

    if args.path:
        target = _resolve_path(args.path)
        files: list[Path] = []
        if target.is_dir():
            files.extend(sorted(target.rglob("trace.jsonl")))
            files.extend(sorted(target.rglob("summary.json")))
        else:
            files.append(target)

        if not files:
            print(f"No trace.jsonl or summary.json files found under {target}", file=sys.stderr)
            return 1

        all_errors: list[str] = []
        seen_runs: set[str] = set()
        for file_path in files:
            trace_path = file_path if file_path.name == "trace.jsonl" else file_path.parent / "trace.jsonl"
            run_key = trace_path.parent.as_posix()
            if run_key in seen_runs:
                continue
            seen_runs.add(run_key)
            run_target = _parse_run_dir(trace_path)
            if run_target is None:
                continue
            result = validate_run(run_target)
            if not result.trace_valid:
                all_errors.extend(result.missing_fields)

        if all_errors:
            for error in all_errors:
                print(error)
            return 1

        print(f"Validated {len(seen_runs)} run(s) successfully.")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
