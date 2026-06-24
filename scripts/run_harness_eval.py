#!/usr/bin/env python3
"""Run harness x benchmark x topology smoke evaluation matrix."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

from malhtb_core.budget import load_budget_calibration
from malhtb_core.logger import trace_run_dir
from malhtb_core.schema import BenchmarkRunConfig, TraceEvent, utc_timestamp
from benchmark_adapters.registry import get_adapter_class
from harnesses import get_harness_adapter, list_harness_names

TOPOLOGY_CONFIGS = {
    "single_agent": "configs/topology_single_agent.yaml",
    "planner_executor": "configs/topology_planner_executor.yaml",
    "planner_executor_critic": "configs/topology_planner_executor_critic.yaml",
}

DEFAULT_BENCHMARKS = ["appworld", "taubench", "multiagentbench", "mafbench"]
DEFAULT_HARNESSES = list_harness_names()
DEFAULT_TOPOLOGIES = ["single_agent", "planner_executor_critic"]
DEFAULT_MODEL_PATH = "/home/test/test12/models/Qwen3-4B-Thinking-2507"
DEFAULT_HARNESS_RESOURCES: dict[str, dict[str, int]] = {
    # API ports spaced by 10: each vLLM may bind an internal worker on (API port + 1).
    "claw-eval": {"gpu_id": 0, "vllm_port": 8350},
    "claw-swe-bench": {"gpu_id": 1, "vllm_port": 8360},
    "wildclawbench": {"gpu_id": 2, "vllm_port": 8370},
    "harness-audit": {"gpu_id": 0, "vllm_port": 8380},
    "harness-bench": {"gpu_id": 1, "vllm_port": 8390},
    "hal-harness": {"gpu_id": 2, "vllm_port": 8400},
}
HARNESS_VLLM_SCRIPT = MALHTB_ROOT / "scripts" / "harness" / "start_vllm_server.sh"
DEFAULT_LOG_DIR = MALHTB_ROOT / "logs" / "harness_eval"


def _harness_eval_log_dir() -> Path:
    raw = os.environ.get("HARNESS_EVAL_LOG_DIR", "")
    if raw:
        return Path(raw)
    return DEFAULT_LOG_DIR


def _log(message: str, *, role: str = "") -> None:
    prefix = f"[{role}] " if role else ""
    print(f"{prefix}{message}", flush=True)


def _is_worker_mode(args: argparse.Namespace, settings: dict[str, Any]) -> bool:
    return bool(
        args.batch_dir
        and args.skip_vllm
        and len(settings["harnesses"]) == 1
    )


def _count_harness_runs(batch_dir: Path, harness: str) -> tuple[int, int]:
    """Return (completed_or_failed, failed) run records for one harness worker."""
    runs_path = batch_dir / "all_runs.jsonl"
    if not runs_path.is_file():
        return 0, 0
    total = 0
    failed = 0
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("harness") != harness:
            continue
        total += 1
        if record.get("status") == "failed":
            failed += 1
    return total, failed


def _load_harness_resources(eval_config: dict[str, Any]) -> dict[str, dict[str, int]]:
    inline = eval_config.get("harness_resources")
    if isinstance(inline, dict) and inline and all(
        isinstance(spec, dict) and "gpu_id" in spec and "vllm_port" in spec for spec in inline.values()
    ):
        return {
            name: {"gpu_id": int(spec["gpu_id"]), "vllm_port": int(spec["vllm_port"])}
            for name, spec in inline.items()
        }

    resource_path = eval_config.get("harness_resources")
    if isinstance(resource_path, str):
        data = _load_yaml(_resolve_path(resource_path))
        resources = data.get("harness_resources", data)
        return {
            name: {"gpu_id": int(spec["gpu_id"]), "vllm_port": int(spec["vllm_port"])}
            for name, spec in resources.items()
        }

    return dict(DEFAULT_HARNESS_RESOURCES)


def _model_config_for_harness(
    base_model_config: dict[str, Any],
    harness_name: str,
    harness_resources: dict[str, dict[str, int]],
) -> dict[str, Any]:
    model_config = dict(base_model_config)
    resource = harness_resources.get(harness_name, {})
    port = int(resource.get("vllm_port", model_config.get("vllm_port", 8350)))
    model_config["vllm_port"] = port
    model_config["api_base"] = f"http://127.0.0.1:{port}/v1"
    model_config["gpu_id"] = int(resource.get("gpu_id", 0))
    model_config.setdefault("model_path", DEFAULT_MODEL_PATH)
    return model_config


def _cleanup_harness_resources(harness_resources: dict[str, dict[str, int]]) -> None:
    stop_script = MALHTB_ROOT / "scripts" / "harness" / "stop_vllm_servers.sh"
    if not stop_script.is_file():
        return
    _log("Cleaning stale harness vLLM on ports 8350/8360/8370 (+legacy 8351/8352) ...", role="COORDINATOR")
    subprocess.run(["bash", str(stop_script), "--vllm-only"], check=False)


def _start_all_harness_vllm(
    harnesses: list[str],
    harness_resources: dict[str, dict[str, int]],
    model_path: str,
) -> None:
    """Launch one vLLM per harness in parallel, then wait for all to become ready."""
    log_dir = _harness_eval_log_dir()
    jobs: list[tuple[str, subprocess.Popen[Any]]] = []

    for harness_name in harnesses:
        resource = harness_resources[harness_name]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(resource["gpu_id"])
        env["VLLM_PORT"] = str(resource["vllm_port"])
        env["MODEL_PATH"] = model_path
        env["HARNESS_NAME"] = harness_name
        env["LOG_DIR"] = str(log_dir)
        env.setdefault("VLLM_WAIT_TIMEOUT_SEC", os.environ.get("VLLM_WAIT_TIMEOUT_SEC", "600"))
        _log(
            f"Launch vLLM: harness={harness_name} gpu={resource['gpu_id']} "
            f"port={resource['vllm_port']}",
            role="COORDINATOR",
        )
        proc = subprocess.Popen(["bash", str(HARNESS_VLLM_SCRIPT)], env=env)
        jobs.append((harness_name, proc))

    exit_code = 0
    for harness_name, proc in jobs:
        code = proc.wait()
        _log(f"vLLM startup finished: harness={harness_name} exit={code}", role="COORDINATOR")
        if code != 0:
            exit_code = code

    if exit_code != 0:
        raise subprocess.CalledProcessError(exit_code, HARNESS_VLLM_SCRIPT)


def _run_postprocess(output_root: Path, batch_dir: Path | None = None, execution: dict[str, Any] | None = None) -> int:
    execution = execution or {}
    scripts = MALHTB_ROOT / "scripts"
    validate_cmd = [sys.executable, str(scripts / "validate_traces.py"), "--results_dir", str(output_root)]
    metrics_cmd = [sys.executable, str(scripts / "compute_harness_metrics.py"), "--results_dir", str(output_root)]
    if batch_dir is not None:
        validate_cmd.extend(["--batch_dir", str(batch_dir)])
        metrics_cmd.extend(["--batch_dir", str(batch_dir)])
    steps = [
        validate_cmd,
        metrics_cmd,
        [sys.executable, str(scripts / "summarize_harness_eval.py"),
         "--metrics_csv", str(output_root / "harness_metrics.csv"),
         "--output_dir", str(output_root)],
    ]
    if execution.get("analyze_step3"):
        analyze_cmd = [
            sys.executable,
            str(scripts / "analyze_step3_budget.py"),
            "--metrics_csv",
            str(output_root / "harness_metrics.csv"),
            "--output_dir",
            str(output_root),
        ]
        if batch_dir is not None:
            analyze_cmd.extend(["--batch_dir", str(batch_dir)])
        steps.append(analyze_cmd)
    exit_code = 0
    for cmd in steps:
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            exit_code = result.returncode
    return exit_code


def _run_parallel_plan_b(args: argparse.Namespace, settings: dict[str, Any]) -> int:
    harnesses: list[str] = settings["harnesses"]
    harness_resources = settings["harness_resources"]
    output_root: Path = settings["output_root"]
    execution = settings.get("execution", {})
    model_path = str(settings["model_config"].get("model_path", DEFAULT_MODEL_PATH))
    log_dir = _harness_eval_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_dir = Path(args.batch_dir) if args.batch_dir else output_root / f"{settings['run_tag']}_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    benchmarks: list[str] = settings["benchmarks"]
    harnesses: list[str] = settings["harnesses"]
    experiment_settings: list[dict[str, str]] = settings["experiment_settings"]
    max_tasks: int = settings["max_tasks_per_benchmark"]
    planned_per_worker = len(benchmarks) * len(experiment_settings) * max_tasks

    _log("=" * 60, role="COORDINATOR")
    _log("MALHTB harness eval — Plan B (parallel workers)", role="COORDINATOR")
    _log(f"batch_dir={batch_dir}", role="COORDINATOR")
    _log(f"model={model_path}", role="COORDINATOR")
    _log(
        f"matrix: {len(benchmarks)} benchmarks x {len(harnesses)} harnesses x "
        f"{len(experiment_settings)} settings x {max_tasks} tasks",
        role="COORDINATOR",
    )
    _log(f"planned_runs_total={planned_per_worker * len(harnesses)} ({planned_per_worker}/harness)", role="COORDINATOR")
    _log(f"log_dir={log_dir}", role="COORDINATOR")
    _log("=" * 60, role="COORDINATOR")

    worker_logs: dict[str, str] = {}

    if execution.get("start_vllm", True) and not args.skip_vllm:
        if os.environ.get("HARNESS_EVAL_CLEAN", "1") != "0":
            _cleanup_harness_resources(harness_resources)
        _log("Starting vLLM servers in parallel (one GPU + port per harness) ...", role="COORDINATOR")
        _start_all_harness_vllm(harnesses, harness_resources, model_path)

    worker_cmd_base = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--sequential",
        "--skip-vllm",
        "--skip-postprocess",
        "--batch-dir",
        str(batch_dir),
    ]
    if args.config:
        worker_cmd_base.extend(["--config", args.config])
    if args.output_dir:
        worker_cmd_base.extend(["--output_dir", args.output_dir])
    if args.model_config:
        worker_cmd_base.extend(["--model_config", args.model_config])
    if args.max_tasks_per_benchmark is not None:
        worker_cmd_base.extend(["--max_tasks_per_benchmark", str(args.max_tasks_per_benchmark)])
    if args.run_tag:
        worker_cmd_base.extend(["--run-tag", args.run_tag])
    if args.split:
        worker_cmd_base.extend(["--split", args.split])
    worker_cmd_base.extend(["--benchmarks", *benchmarks])
    if args.topologies:
        worker_cmd_base.extend(["--topologies", *args.topologies])

    coordinator_manifest = {
        "run_tag": settings["run_tag"],
        "timestamp": timestamp,
        "batch_dir": str(batch_dir),
        "benchmarks": benchmarks,
        "harnesses": harnesses,
        "experiment_settings": experiment_settings,
        "max_tasks_per_benchmark": max_tasks,
        "planned_runs_per_worker": planned_per_worker,
        "planned_runs_total": planned_per_worker * len(harnesses),
    }
    (batch_dir / "manifest.json").write_text(
        json.dumps(coordinator_manifest, indent=2),
        encoding="utf-8",
    )

    processes: list[tuple[str, subprocess.Popen[Any], Path, Any]] = []
    for harness_name in harnesses:
        resource = harness_resources[harness_name]
        cmd = list(worker_cmd_base)
        cmd.extend(["--harnesses", harness_name])
        cmd.extend(["--api-base", f"http://127.0.0.1:{resource['vllm_port']}/v1"])
        worker_log = log_dir / (
            f"worker_{harness_name}_gpu{resource['gpu_id']}_{timestamp}.log"
        )
        worker_logs[harness_name] = str(worker_log)
        log_handle = worker_log.open("w", encoding="utf-8", buffering=1)
        log_handle.write(
            f"# harness={harness_name} gpu={resource['gpu_id']} "
            f"port={resource['vllm_port']} planned_runs={planned_per_worker}\n"
            f"# cmd={' '.join(cmd)}\n\n"
        )
        log_handle.flush()
        _log(
            f"Launch worker: harness={harness_name} gpu={resource['gpu_id']} "
            f"port={resource['vllm_port']} log={worker_log}",
            role="COORDINATOR",
        )
        process = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        processes.append((harness_name, process, worker_log, log_handle))

    coordinator_meta = {
        "role": "coordinator",
        "timestamp": timestamp,
        "batch_dir": str(batch_dir),
        "log_dir": str(log_dir),
        "planned_runs_per_worker": planned_per_worker,
        "worker_logs": worker_logs,
        "harness_resources": harness_resources,
    }
    (batch_dir / "coordinator.json").write_text(
        json.dumps(coordinator_meta, indent=2),
        encoding="utf-8",
    )

    exit_code = 0
    poll_interval = int(os.environ.get("HARNESS_EVAL_POLL_SEC", "30"))

    while True:
        status_parts: list[str] = []
        for harness_name, process, _, _ in processes:
            if process.poll() is None:
                done, failed = _count_harness_runs(batch_dir, harness_name)
                status_parts.append(f"{harness_name}=running({done}/{planned_per_worker}, fail={failed})")
            else:
                code = process.returncode
                done, failed = _count_harness_runs(batch_dir, harness_name)
                status_parts.append(
                    f"{harness_name}=done(exit={code}, runs={done}/{planned_per_worker}, fail={failed})"
                )
        _log(" | ".join(status_parts), role="COORDINATOR")
        if all(process.poll() is not None for _, process, _, _ in processes):
            break
        time.sleep(poll_interval)

    for harness_name, process, worker_log, log_handle in processes:
        log_handle.close()
        code = process.returncode or 0
        done, failed = _count_harness_runs(batch_dir, harness_name)
        _log(
            f"Worker finished: harness={harness_name} exit={code} "
            f"runs={done}/{planned_per_worker} failed={failed} log={worker_log}",
            role="COORDINATOR",
        )
        if code != 0:
            exit_code = code

    if execution.get("postprocess", True) and not args.skip_postprocess:
        _log("Starting postprocess (validate / metrics / summary) ...", role="COORDINATOR")
        post_code = _run_postprocess(output_root, batch_dir, settings.get("execution"))
        if post_code != 0:
            exit_code = post_code
        _log(f"Postprocess exit={post_code}", role="COORDINATOR")

    _log("=" * 60, role="COORDINATOR")
    _log(f"batch_dir={batch_dir}", role="COORDINATOR")
    for harness_name, log_path in worker_logs.items():
        _log(f"worker_log[{harness_name}]={log_path}", role="COORDINATOR")
    _log(f"exit_code={exit_code}", role="COORDINATOR")
    _log("=" * 60, role="COORDINATOR")
    return exit_code


def _load_class(path: str):
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = MALHTB_ROOT / resolved
    return resolved


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_topology(topology_name: str) -> dict[str, Any]:
    if topology_name not in TOPOLOGY_CONFIGS:
        known = ", ".join(sorted(TOPOLOGY_CONFIGS))
        raise ValueError(f"Unknown topology '{topology_name}'. Expected one of: {known}")
    return _load_yaml(_resolve_path(TOPOLOGY_CONFIGS[topology_name]))


def _create_benchmark_adapter(
    benchmark_name: str,
    *,
    split: str,
    max_tasks: int,
    evaluator: str,
):
    adapter_cls = get_adapter_class(benchmark_name)
    return adapter_cls(
        malhtb_root=MALHTB_ROOT,
        config=BenchmarkRunConfig(
            benchmark=benchmark_name,
            split=split,
            max_tasks=max_tasks,
            evaluator=evaluator,
        ),
    )


def _make_run_id(harness_name: str, benchmark_name: str, topology_name: str, task_id: str) -> str:
    safe_task_id = task_id.replace("/", "_")
    return f"{harness_name}_{benchmark_name}_{topology_name}_{safe_task_id}_{uuid.uuid4().hex[:8]}"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _write_failed_run_artifacts(
    *,
    output_root: Path,
    benchmark: str,
    harness: str,
    topology_name: str,
    task_id: str,
    run_id: str,
    model_name: str,
    error: str,
    wall_time_sec: float,
) -> tuple[str, str]:
    run_dir = trace_run_dir(output_root, benchmark, harness, topology_name, task_id, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "trace.jsonl"
    summary_path = run_dir / "summary.json"

    events = [
        TraceEvent.task_start(
            benchmark=benchmark,
            task_id=task_id,
            harness=harness,
            topology=topology_name,
            run_id=run_id,
            model=model_name,
        ).to_dict(),
        TraceEvent.error_event(stage="run", agent="system", message=error).to_dict(),
    ]
    trace_path.write_text(
        "\n".join(json.dumps(event, ensure_ascii=False) for event in events) + "\n",
        encoding="utf-8",
    )

    summary = {
        "run_id": run_id,
        "benchmark": benchmark,
        "task_id": task_id,
        "harness": harness,
        "topology": topology_name,
        "model": model_name,
        "success": None,
        "score": None,
        "total_tokens": 0,
        "communication_tokens": 0,
        "tool_calls": 0,
        "wall_time_sec": round(wall_time_sec, 4),
        "trace_valid": True,
        "error": error,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return str(trace_path), str(summary_path)


def _build_run_record(
    *,
    run_id: str,
    benchmark: str,
    harness: str,
    topology: str,
    task_id: str,
    model: str,
    status: str,
    success: bool | None,
    score: float | None,
    total_tokens: int,
    communication_tokens: int,
    tool_calls: int,
    wall_time_sec: float,
    trace_path: str,
    summary_path: str,
    trace_valid: bool | None,
    error: str | None,
    started_at: str,
    finished_at: str,
    budget_profile: str = "default",
    setting_id: str | None = None,
    budget_exhausted: bool = False,
    model_turns: int = 0,
    milestone_completion_rate: float | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "benchmark": benchmark,
        "harness": harness,
        "topology": topology,
        "task_id": task_id,
        "model": model,
        "status": status,
        "success": success,
        "score": score,
        "total_tokens": total_tokens,
        "communication_tokens": communication_tokens,
        "tool_calls": tool_calls,
        "wall_time_sec": wall_time_sec,
        "trace_path": trace_path,
        "summary_path": summary_path,
        "trace_valid": trace_valid,
        "error": error,
        "started_at": started_at,
        "finished_at": finished_at,
        "budget_profile": budget_profile,
        "setting_id": setting_id,
        "budget_exhausted": budget_exhausted,
        "model_turns": model_turns,
        "milestone_completion_rate": milestone_completion_rate,
    }


def _collect_experiment_settings(eval_config: dict[str, Any], topologies: list[str]) -> list[dict[str, str]]:
    settings: list[dict[str, str]] = []
    for item in eval_config.get("experiment_settings", []):
        settings.append(
            {
                "id": str(item.get("id") or f"{item['topology']}_{item.get('budget_profile', 'default')}"),
                "topology": str(item["topology"]),
                "budget_profile": str(item.get("budget_profile", "default")),
            }
        )
    for item in eval_config.get("supplementary_settings", []):
        settings.append(
            {
                "id": str(item.get("id") or f"{item['topology']}_{item.get('budget_profile', 'default')}"),
                "topology": str(item["topology"]),
                "budget_profile": str(item.get("budget_profile", "default")),
            }
        )
    if settings:
        return settings

    return [
        {
            "id": f"{topology_name}_default",
            "topology": topology_name,
            "budget_profile": "default",
        }
        for topology_name in topologies
    ]


def _build_matrix(
    benchmarks: list[str],
    harnesses: list[str],
    experiment_settings: list[dict[str, str]],
    benchmark_tasks: dict[str, list[str]],
) -> list[dict[str, str]]:
    matrix: list[dict[str, str]] = []
    for benchmark_name in benchmarks:
        for harness_name in harnesses:
            for setting in experiment_settings:
                topology_name = setting["topology"]
                for task_id in benchmark_tasks[benchmark_name]:
                    matrix.append(
                        {
                            "benchmark": benchmark_name,
                            "harness": harness_name,
                            "topology": topology_name,
                            "task_id": task_id,
                            "budget_profile": setting["budget_profile"],
                            "setting_id": setting["id"],
                        }
                    )
    return matrix


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MALHTB harness smoke evaluation matrix.")
    parser.add_argument(
        "--config",
        default=str(MALHTB_ROOT / "configs" / "harness_eval_smoke.yaml"),
        help="Path to harness eval config YAML",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Benchmark names (default: all five smoke benchmarks)",
    )
    parser.add_argument(
        "--harnesses",
        nargs="+",
        default=None,
        help="Harness names (default: all official harnesses under mafbench/repos)",
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        default=None,
        help="Topology names (default: single_agent planner_executor_critic)",
    )
    parser.add_argument(
        "--max_tasks_per_benchmark",
        type=int,
        default=None,
        help="Maximum tasks to run per benchmark (default: 2)",
    )
    parser.add_argument(
        "--model_config",
        default=None,
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Root directory for per-run artifacts",
    )
    parser.add_argument(
        "--run_tag",
        default=None,
        help="Batch run tag prefix (default: harness_eval_smoke)",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Benchmark split name (default: smoke)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print matrix only")
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Force sequential execution (disable default Plan B parallel harness workers)",
    )
    parser.add_argument("--skip-vllm", action="store_true", help="Do not start harness vLLM servers")
    parser.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Skip validate/metrics/summary after parallel workers finish",
    )
    parser.add_argument(
        "--batch-dir",
        default=None,
        help="Reuse an existing batch directory (parallel worker mode)",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="Override OpenAI-compatible API base for this worker",
    )
    # Backward-compatible aliases
    parser.add_argument("--harness", action="append", help=argparse.SUPPRESS)
    parser.add_argument("--benchmark", action="append", help=argparse.SUPPRESS)
    return parser.parse_args()


def _resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    eval_config: dict[str, Any] = {}
    if args.config:
        eval_config = _load_yaml(_resolve_path(args.config))

    benchmarks = args.benchmarks or args.benchmark or eval_config.get("benchmarks", DEFAULT_BENCHMARKS)
    harnesses = args.harnesses or args.harness or eval_config.get("harnesses", DEFAULT_HARNESSES)
    topologies = args.topologies or eval_config.get("topologies")
    if not topologies:
        topologies = sorted(
            {
                str(item["topology"])
                for item in eval_config.get("experiment_settings", [])
                + eval_config.get("supplementary_settings", [])
            }
        ) or DEFAULT_TOPOLOGIES

    for name in topologies:
        if name not in TOPOLOGY_CONFIGS:
            known = ", ".join(sorted(TOPOLOGY_CONFIGS))
            raise ValueError(f"Unknown topology '{name}'. Expected one of: {known}")

    for name in harnesses:
        if name not in list_harness_names():
            known = ", ".join(sorted(list_harness_names()))
            raise ValueError(f"Unknown harness '{name}'. Expected one of: {known}")

    benchmark_defaults = eval_config.get("benchmark_defaults", {})
    harness_defaults = eval_config.get("harness_defaults", {})
    budget_calibration_path = eval_config.get("budget_calibration")
    budget_calibration = load_budget_calibration(budget_calibration_path) if budget_calibration_path else {}

    model_config_path = _resolve_path(
        args.model_config or eval_config.get("model_config", "configs/model_qwen3_4b_thinking.yaml")
    )
    model_config = _load_yaml(model_config_path)
    model_config.setdefault("model_path", DEFAULT_MODEL_PATH)
    output_root = _resolve_path(args.output_dir or eval_config.get("output_dir", "results/harness_eval"))

    max_tasks = args.max_tasks_per_benchmark
    if max_tasks is None:
        max_tasks = benchmark_defaults.get("max_tasks", eval_config.get("max_tasks_per_benchmark", 2))

    execution = eval_config.get("execution", {"mode": "parallel_plan_b"})
    harness_resources = _load_harness_resources(eval_config)

    experiment_settings = _collect_experiment_settings(eval_config, topologies)
    topology_names = sorted({setting["topology"] for setting in experiment_settings})
    for name in topology_names:
        if name not in TOPOLOGY_CONFIGS:
            known = ", ".join(sorted(TOPOLOGY_CONFIGS))
            raise ValueError(f"Unknown topology '{name}'. Expected one of: {known}")

    return {
        "benchmarks": benchmarks,
        "harnesses": harnesses,
        "topologies": topologies,
        "topology_names": topology_names,
        "experiment_settings": experiment_settings,
        "max_tasks_per_benchmark": int(max_tasks),
        "model_config": model_config,
        "model_config_path": str(model_config_path),
        "output_root": output_root,
        "run_tag": args.run_tag or eval_config.get("run_tag", "harness_eval_smoke"),
        "split": args.split or benchmark_defaults.get("split", "smoke"),
        "evaluator": benchmark_defaults.get("evaluator", "official"),
        "harness_defaults": harness_defaults,
        "harness_resources": harness_resources,
        "execution": execution,
        "config_path": str(_resolve_path(args.config)) if args.config else None,
        "api_base_override": args.api_base,
        "budget_calibration_path": str(_resolve_path(budget_calibration_path)) if budget_calibration_path else None,
        "budget_calibration": budget_calibration,
        "eval_config": eval_config,
    }


def main() -> int:
    args = _parse_args()
    settings = _resolve_settings(args)

    execution_mode = str(settings.get("execution", {}).get("mode", "parallel_plan_b"))
    use_parallel_plan_b = (
        not args.sequential
        and execution_mode == "parallel_plan_b"
        and len(settings["harnesses"]) > 1
        and not args.batch_dir
    )
    if use_parallel_plan_b and not args.dry_run:
        return _run_parallel_plan_b(args, settings)

    benchmarks: list[str] = settings["benchmarks"]
    harnesses: list[str] = settings["harnesses"]
    experiment_settings: list[dict[str, str]] = settings["experiment_settings"]
    topology_names: list[str] = settings["topology_names"]
    max_tasks_per_benchmark: int = settings["max_tasks_per_benchmark"]
    harness_resources: dict[str, dict[str, int]] = settings["harness_resources"]
    harness_defaults: dict[str, Any] = settings["harness_defaults"]
    output_root: Path = settings["output_root"]

    if len(harnesses) == 1:
        model_config = _model_config_for_harness(
            settings["model_config"],
            harnesses[0],
            harness_resources,
        )
        if settings.get("api_base_override"):
            model_config["api_base"] = settings["api_base_override"]
    else:
        model_config = dict(settings["model_config"])
        if settings.get("api_base_override"):
            model_config["api_base"] = settings["api_base_override"]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_dir = Path(args.batch_dir) if args.batch_dir else output_root / f"{settings['run_tag']}_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    benchmark_tasks: dict[str, list[str]] = {}
    for benchmark_name in benchmarks:
        adapter = _create_benchmark_adapter(
            benchmark_name,
            split=settings["split"],
            max_tasks=max_tasks_per_benchmark,
            evaluator=settings["evaluator"],
        )
        benchmark_tasks[benchmark_name] = adapter.list_tasks(settings["split"], max_tasks_per_benchmark)

    matrix = _build_matrix(benchmarks, harnesses, experiment_settings, benchmark_tasks)
    worker_mode = _is_worker_mode(args, settings)
    manifest_name = f"manifest_{harnesses[0]}.json" if worker_mode else "manifest.json"
    manifest = {
        "run_tag": settings["run_tag"],
        "timestamp": timestamp,
        "batch_dir": str(batch_dir),
        "output_root": str(output_root),
        "config": settings["config_path"],
        "model_config": settings["model_config_path"],
        "budget_calibration": settings.get("budget_calibration_path"),
        "benchmarks": benchmarks,
        "harnesses": harnesses,
        "topologies": topology_names,
        "experiment_settings": experiment_settings,
        "max_tasks_per_benchmark": max_tasks_per_benchmark,
        "expected_runs": len(benchmarks) * len(harnesses) * len(experiment_settings) * max_tasks_per_benchmark,
        "planned_runs": len(matrix),
        "benchmark_tasks": benchmark_tasks,
        "matrix": matrix,
        "dry_run": args.dry_run,
    }
    (batch_dir / manifest_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Planned runs: {len(matrix)} "
        f"({len(benchmarks)} benchmarks x {len(harnesses)} harnesses x "
        f"{len(experiment_settings)} settings x up to {max_tasks_per_benchmark} tasks)"
    )

    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0

    execution = settings.get("execution", {})
    if (
        execution.get("start_vllm", True)
        and not args.skip_vllm
        and len(harnesses) == 1
        and not worker_mode
    ):
        harness_name = harnesses[0]
        resource = harness_resources[harness_name]
        model_path = str(model_config.get("model_path", DEFAULT_MODEL_PATH))
        if os.environ.get("HARNESS_EVAL_CLEAN", "1") != "0":
            _cleanup_harness_resources({harness_name: resource})
        print(f"Starting vLLM for harness={harness_name} gpu={resource['gpu_id']} port={resource['vllm_port']}")
        _start_all_harness_vllm([harness_name], {harness_name: resource}, model_path)

    worker_role = f"WORKER {harnesses[0]}" if worker_mode else ""
    if worker_mode:
        resource = harness_resources[harnesses[0]]
        _log("=" * 60, role=worker_role)
        _log(f"batch_dir={batch_dir}", role=worker_role)
        _log(
            f"gpu={resource.get('gpu_id')} api_base={model_config.get('api_base')}",
            role=worker_role,
        )
        _log(f"planned_runs={len(matrix)}", role=worker_role)
        _log("=" * 60, role=worker_role)

    all_runs_path = batch_dir / "all_runs.jsonl"
    topology_cache = {name: _load_topology(name) for name in topology_names}
    model_name = str(model_config.get("model_name", model_config.get("model", "unknown")))

    completed = 0
    failed = 0

    for index, item in enumerate(matrix, start=1):
        benchmark_name = item["benchmark"]
        harness_name = item["harness"]
        topology_name = item["topology"]
        task_id = item["task_id"]
        budget_profile = item.get("budget_profile", "default")
        setting_id = item.get("setting_id")
        run_id = _make_run_id(harness_name, benchmark_name, topology_name, task_id)
        started_at = utc_timestamp()
        started = time.perf_counter()

        print(
            f"[{worker_role or 'RUN'} {index}/{len(matrix)}] "
            f"{benchmark_name}/{harness_name}/{topology_name}/{budget_profile}/{task_id} run_id={run_id}",
            flush=True,
        )

        trace_path = ""
        summary_path = ""
        record: dict[str, Any]

        try:
            harness_adapter = get_harness_adapter(harness_name)
            benchmark = _create_benchmark_adapter(
                benchmark_name,
                split=settings["split"],
                max_tasks=max_tasks_per_benchmark,
                evaluator=settings["evaluator"],
            )
            task_payload = benchmark.load_task(task_id)
            topology = topology_cache[topology_name]
            agents = topology.get("agents", [])

            run_config = {
                "run_id": run_id,
                "output_root": str(output_root),
                "benchmark": benchmark_name,
                "topology": topology_name,
                "benchmark_evaluator": benchmark.as_evaluator(),
                "max_steps": harness_defaults.get("max_steps", 20),
                "seed": harness_defaults.get("seed"),
                "enable_model_call": harness_defaults.get("enable_model_call", False),
                "budget_profile": budget_profile,
                "setting_id": setting_id,
                "budget_calibration": settings.get("budget_calibration_path"),
                "_budget_calibration_data": settings.get("budget_calibration"),
            }

            result = harness_adapter.run(
                task=task_payload,
                topology=topology,
                agents=agents,
                tools=benchmark.get_tools(task_payload),
                model_config=model_config,
                run_config=run_config,
            )

            finished_at = utc_timestamp()
            status = "failed" if result.error else "completed"
            if result.error:
                failed += 1
            else:
                completed += 1

            summary_data = json.loads(Path(result.summary_path).read_text(encoding="utf-8"))
            record = _build_run_record(
                run_id=result.run_id,
                benchmark=result.benchmark,
                harness=result.harness,
                topology=result.topology,
                task_id=result.task_id,
                model=result.model,
                status=status,
                success=result.success,
                score=result.score,
                total_tokens=result.total_tokens,
                communication_tokens=result.communication_tokens,
                tool_calls=result.tool_calls,
                wall_time_sec=result.wall_time_sec,
                trace_path=result.trace_path,
                summary_path=result.summary_path,
                trace_valid=result.trace_valid,
                error=result.error,
                started_at=started_at,
                finished_at=finished_at,
                budget_profile=budget_profile,
                setting_id=setting_id,
                budget_exhausted=bool(summary_data.get("budget_exhausted", False)),
                model_turns=int(summary_data.get("model_turns", 0)),
                milestone_completion_rate=summary_data.get("milestone_completion_rate"),
            )
        except Exception as exc:
            failed += 1
            finished_at = utc_timestamp()
            wall_time_sec = round(time.perf_counter() - started, 4)
            error = f"{type(exc).__name__}: {exc}"
            trace_path, summary_path = _write_failed_run_artifacts(
                output_root=output_root,
                benchmark=benchmark_name,
                harness=harness_name,
                topology_name=topology_name,
                task_id=task_id,
                run_id=run_id,
                model_name=model_name,
                error=error,
                wall_time_sec=wall_time_sec,
            )
            record = _build_run_record(
                run_id=run_id,
                benchmark=benchmark_name,
                harness=harness_name,
                topology=topology_name,
                task_id=task_id,
                model=model_name,
                status="failed",
                success=None,
                score=None,
                total_tokens=0,
                communication_tokens=0,
                tool_calls=0,
                wall_time_sec=wall_time_sec,
                trace_path=trace_path,
                summary_path=summary_path,
                trace_valid=True,
                error=error,
                started_at=started_at,
                finished_at=finished_at,
                budget_profile=budget_profile,
                setting_id=setting_id,
            )
            print(f"  FAILED: {error}", file=sys.stderr)
            traceback.print_exc()

        _append_jsonl(all_runs_path, record)

    summary = {
        "batch_dir": str(batch_dir),
        "all_runs_path": str(all_runs_path),
        "planned_runs": len(matrix),
        "completed_runs": completed,
        "failed_runs": failed,
    }
    (batch_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if worker_mode:
        _log(
            f"DONE planned={len(matrix)} completed={completed} failed={failed} "
            f"all_runs={all_runs_path}",
            role=worker_role,
        )
    else:
        print(f"Wrote {all_runs_path}")
        print(f"Completed: {completed}, Failed: {failed}, Total: {len(matrix)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
