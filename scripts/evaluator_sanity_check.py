#!/usr/bin/env python3
"""Evaluator sanity checks for benchmarks with 0/12 harness evaluator pass.

Three checks per task:
  1. gold_artifacts  - inject perfect evaluator inputs; verify parser/plumbing
  2. official_baseline - use official agent output or saved simulation results
  3. model_sample      - summarize existing model runs (4B/30B) when available

Usage:
  python scripts/evaluator_sanity_check.py
  python scripts/evaluator_sanity_check.py --benchmarks appworld taubench
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

MALHTB_ROOT = Path(__file__).resolve().parents[1]
if str(MALHTB_ROOT) not in sys.path:
    sys.path.insert(0, str(MALHTB_ROOT))

from benchmark_adapters.appworld_adapter import AppWorldAdapter
from benchmark_adapters.appworld_bridge import (
    DEFAULT_EXPERIMENT_NAME,
    evaluate_appworld_official,
    invoke_official_evaluate_task,
    task_output_dbs_path,
)
from benchmark_adapters.mafbench_adapter import MAFBenchAdapter
from benchmark_adapters.multiagentbench_adapter import MultiAgentBenchAdapter
from benchmark_adapters.official_eval import (
    evaluate_appworld,
    evaluate_mafbench,
    evaluate_multiagentbench,
    evaluate_taubench,
)
from benchmark_adapters.taubench_adapter import TauBenchAdapter


SANITY_TASKS: dict[str, list[str]] = {
    "appworld": ["09b0ee6_1", "166f4ff_1", "29a7b7e_1"],
    "taubench": ["tau3_smoke_0", "tau3_smoke_1", "retail/2"],
    "mafbench": [
        "single_agent/direct_llm_smoke",
        "single_agent/crew_csqa_smoke",
    ],
    "multiagentbench": ["database/task_1", "database/task_2", "research/task_1"],
}

TAU_SMOKE_TO_OFFICIAL = {
    "tau3_smoke_0": "0",
    "tau3_smoke_1": "1",
    "retail/2": "2",
}

DEFAULT_TAU_SIM = (
    MALHTB_ROOT
    / "taubench/repos/tau2-bench/data/simulations"
    / "qwen3_4b_thinking_tau3_20260613_164005_retail/results.json"
)


@dataclass
class CheckResult:
    benchmark: str
    task_id: str
    check: str
    passed: bool | None
    score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    verdict: str = ""


def _gold_artifacts(benchmark: str, task_id: str) -> dict[str, Any]:
    if benchmark == "appworld":
        return {"appworld_eval": {"success": True, "score": 1.0, "passed": True}}
    if benchmark == "taubench":
        return {"tau_result": {"reward": 1.0, "success": True}}
    if benchmark == "mafbench":
        return {"maf_result": {"accuracy": 1.0, "success": True}}
    if benchmark == "multiagentbench":
        return {"marble_result": {"score": 1.0, "success": True}}
    raise KeyError(benchmark)


def _eval_fn(benchmark: str) -> Callable[..., Any]:
    return {
        "appworld": evaluate_appworld,
        "taubench": evaluate_taubench,
        "mafbench": evaluate_mafbench,
        "multiagentbench": evaluate_multiagentbench,
    }[benchmark]


def _load_task(benchmark: str, task_id: str) -> dict[str, Any]:
    adapter = {
        "appworld": AppWorldAdapter,
        "taubench": TauBenchAdapter,
        "mafbench": MAFBenchAdapter,
        "multiagentbench": MultiAgentBenchAdapter,
    }[benchmark](malhtb_root=MALHTB_ROOT)
    if benchmark == "taubench" and task_id.startswith("retail/"):
        idx = task_id.split("/", 1)[1]
        return {
            "task_id": task_id,
            "benchmark": "taubench",
            "domain": "retail",
            "repo_root": str(MALHTB_ROOT / "taubench/repos/tau2-bench"),
            "official_task_id": idx,
        }
    return adapter.load_task(task_id)


def check_gold_artifacts(benchmark: str, task_id: str) -> CheckResult:
    task = _load_task(benchmark, task_id)
    artifacts = _gold_artifacts(benchmark, task_id)
    result = _eval_fn(benchmark)(task, artifacts)
    passed = bool(result.passed)
    return CheckResult(
        benchmark=benchmark,
        task_id=task_id,
        check="gold_artifacts",
        passed=passed,
        score=result.score,
        details=result.details,
        verdict="evaluator_ok" if passed else "evaluator_broken",
    )


def check_appworld_baseline(task_id: str) -> CheckResult:
    adapter = AppWorldAdapter(malhtb_root=MALHTB_ROOT)
    task = adapter.load_task(task_id)
    appworld_root = Path(task["appworld_root"])
    experiment = DEFAULT_EXPERIMENT_NAME
    dbs = task_output_dbs_path(appworld_root, experiment, task_id)
    if not dbs.is_dir():
        return CheckResult(
            benchmark="appworld",
            task_id=task_id,
            check="official_baseline",
            passed=None,
            details={"error": f"missing official agent dbs: {dbs}"},
            verdict="no_baseline_output",
        )
    artifacts = {"experiment_name": experiment, "force_official_eval": True}
    result = evaluate_appworld_official(
        task,
        artifacts,
        appworld_project_root=MALHTB_ROOT / "appworld",
        appworld_root=appworld_root,
    )
    passed = bool(result.passed)
    verdict = "baseline_pass" if passed else "baseline_fail_or_partial"
    return CheckResult(
        benchmark="appworld",
        task_id=task_id,
        check="official_baseline",
        passed=passed,
        score=result.score,
        details=result.details,
        verdict=verdict,
    )


def _load_tau_simulation(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_task: dict[str, dict[str, Any]] = {}
    for sim in data.get("simulations", []):
        tid = str(sim.get("task_id", ""))
        reward_info = sim.get("reward_info") or {}
        reward = reward_info.get("reward")
        if reward is None:
            continue
        by_task[tid] = {
            "reward": float(reward),
            "success": float(reward) >= 1.0,
            "source_sim": str(path),
            "trial": sim.get("trial"),
        }
    return by_task


def check_taubench_baseline(task_id: str, sim_path: Path) -> CheckResult:
    task = _load_task("taubench", task_id)
    official_id = TAU_SMOKE_TO_OFFICIAL.get(task_id, task_id.split("/")[-1])
    sim_index = _load_tau_simulation(sim_path) if sim_path.is_file() else {}
    sim_row = sim_index.get(official_id)
    if sim_row is None:
        return CheckResult(
            benchmark="taubench",
            task_id=task_id,
            check="official_baseline",
            passed=None,
            details={"error": f"no simulation for official task {official_id}", "sim_path": str(sim_path)},
            verdict="no_baseline_output",
        )
    artifacts = {"tau_result": sim_row}
    result = evaluate_taubench(task, artifacts)
    return CheckResult(
        benchmark="taubench",
        task_id=task_id,
        check="official_baseline",
        passed=bool(result.passed),
        score=result.score,
        details={**result.details, "official_task_id": official_id, **sim_row},
        verdict="baseline_pass" if result.passed else "baseline_fail",
    )


def check_taubench_model_sample(task_id: str, sim_path: Path) -> CheckResult:
    official_id = TAU_SMOKE_TO_OFFICIAL.get(task_id, task_id.split("/")[-1])
    sim_index = _load_tau_simulation(sim_path) if sim_path.is_file() else {}
    sim_row = sim_index.get(official_id)
    if sim_row is None:
        return CheckResult(
            benchmark="taubench",
            task_id=task_id,
            check="model_sample_qwen3_4b",
            passed=None,
            details={"sim_path": str(sim_path)},
            verdict="no_model_output",
        )
    reward = sim_row["reward"]
    return CheckResult(
        benchmark="taubench",
        task_id=task_id,
        check="model_sample_qwen3_4b",
        passed=bool(reward >= 1.0),
        score=reward,
        details={"model": "Qwen3-4B-Thinking-2507", "official_task_id": official_id, **sim_row},
        verdict="model_pass" if reward >= 1.0 else "model_fail",
    )


def check_harness_runtime_artifacts(benchmark: str, task_id: str) -> CheckResult:
    """Show what current harness runtime actually writes (explains 0/12)."""
    task = _load_task(benchmark, task_id)
    artifacts: dict[str, Any] = {}
    if benchmark == "taubench":
        from benchmark_adapters.runtime import taubench as rt

        step = rt.env_step(task, "sanity probe action", artifacts=artifacts)
    elif benchmark == "mafbench":
        from benchmark_adapters.runtime import mafbench as rt

        step = rt.tool_invoke(task, tool_name="probe", arguments={}, artifacts=artifacts)
    elif benchmark == "multiagentbench":
        from benchmark_adapters.runtime import multiagentbench as rt

        step = rt.agent_step(task, message="sanity probe", artifacts=artifacts)
    else:
        return CheckResult(
            benchmark=benchmark,
            task_id=task_id,
            check="harness_runtime_probe",
            passed=None,
            verdict="skipped",
        )

    result = _eval_fn(benchmark)(task, artifacts)
    return CheckResult(
        benchmark=benchmark,
        task_id=task_id,
        check="harness_runtime_probe",
        passed=bool(result.passed) if result.passed is not None else False,
        score=result.score,
        details={"artifacts_keys": list(artifacts.keys()), "eval_details": result.details, "raw": result.raw},
        verdict="runtime_produces_fail" if not result.passed else "runtime_produces_pass",
    )


def check_mafbench_baseline(task_id: str) -> CheckResult:
    """MAFBench has no saved official results in-repo; probe harness + note."""
    runtime = check_harness_runtime_artifacts("mafbench", task_id)
    runtime.check = "official_baseline"
    runtime.details["note"] = (
        "No precomputed MAFBench result JSON in repo; "
        "official scripts require live LLM (direct_llm / crewai_test)."
    )
    runtime.verdict = "harness_stub_no_official_output"
    return runtime


def check_multiagentbench_baseline(task_id: str) -> CheckResult:
    runtime = check_harness_runtime_artifacts("multiagentbench", task_id)
    runtime.check = "official_baseline"
    runtime.details["note"] = (
        "MARBLE engine not invoked by harness runtime; "
        "research tasks need full marble/main.py + LLM judge."
    )
    runtime.verdict = "harness_stub_no_official_output"
    return runtime


def summarize_benchmark(results: list[CheckResult]) -> dict[str, Any]:
    by_check = {r.check: r for r in results}
    gold = by_check.get("gold_artifacts")
    baseline = by_check.get("official_baseline")
    model = next((r for r in results if r.check.startswith("model_sample")), None)
    runtime = by_check.get("harness_runtime_probe")

    diagnosis = "unknown"
    if gold and gold.passed:
        if baseline and baseline.verdict == "harness_stub_no_official_output":
            diagnosis = "harness_runtime_stub_not_evaluator"
        elif baseline and baseline.passed:
            diagnosis = "evaluator_and_baseline_ok"
        elif baseline and baseline.passed is False:
            if model and model.passed:
                diagnosis = "baseline_fail_but_stronger_model_passes"
            elif model and model.passed is False:
                diagnosis = "task_hard_for_qwen4b_baseline_also_fails"
            else:
                diagnosis = "baseline_fail_model_untested"
        elif baseline and baseline.passed is None:
            diagnosis = "no_baseline_output"
    elif gold and not gold.passed:
        diagnosis = "evaluator_broken"

    return {
        "diagnosis": diagnosis,
        "gold_pass": gold.passed if gold else None,
        "baseline_pass": baseline.passed if baseline else None,
        "model_pass": model.passed if model else None,
        "recommendation": _recommendation(diagnosis),
    }


def _recommendation(diagnosis: str) -> str:
    mapping = {
        "evaluator_and_baseline_ok": "可进第三步；若 harness 仍 0 分，优先修 agent/runtime 产物。",
        "harness_runtime_stub_not_evaluator": "evaluator 正常；0/12 因 harness runtime 未接官方执行/硬编码 fail。先接 subprocess 再跑 harness。",
        "baseline_fail_model_untested": "官方 baseline 未 pass；需确认是任务太难还是 agent 未跑完。",
        "task_hard_for_qwen4b_baseline_also_fails": "Qwen3-4B 官方 baseline 也失败；换 easy split 或更强模型。",
        "baseline_fail_but_stronger_model_passes": "4B 弱但强模型可过；第三步可用 easy split + 强模型抽样。",
        "no_baseline_output": "缺官方 baseline 输出；先跑官方脚本产出 reference，再决定能否进第三步。",
        "evaluator_broken": "优先修 evaluator 桥接。",
    }
    return mapping.get(diagnosis, "需人工复核。")


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Evaluator Sanity Check Report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Per-benchmark diagnosis",
        "",
    ]
    for bench, summary in report["summaries"].items():
        lines.append(f"### {bench}")
        lines.append(f"- **Diagnosis**: `{summary['diagnosis']}`")
        lines.append(f"- **Gold artifacts pass**: {summary['gold_pass']}")
        lines.append(f"- **Official baseline pass**: {summary['baseline_pass']}")
        lines.append(f"- **Model sample pass**: {summary['model_pass']}")
        lines.append(f"- **Recommendation**: {summary['recommendation']}")
        lines.append("")

    lines.extend(["## Detailed results", "", "| Benchmark | Task | Check | Pass | Score | Verdict |", "|---|---|---|:---:|---:|---|"])
    for row in report["results"]:
        passed = "" if row["passed"] is None else str(row["passed"])
        score = "" if row["score"] is None else f"{row['score']:.3f}"
        lines.append(
            f"| {row['benchmark']} | {row['task_id']} | {row['check']} | {passed} | {score} | {row['verdict']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluator sanity checks for 0/12 benchmarks")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["appworld", "taubench", "mafbench", "multiagentbench"],
    )
    parser.add_argument("--tau-sim", type=Path, default=DEFAULT_TAU_SIM)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MALHTB_ROOT / "results/evaluator_sanity",
    )
    args = parser.parse_args()

    all_results: list[CheckResult] = []
    for benchmark in args.benchmarks:
        tasks = SANITY_TASKS.get(benchmark, [])
        for task_id in tasks:
            all_results.append(check_gold_artifacts(benchmark, task_id))
            if benchmark == "appworld":
                all_results.append(check_appworld_baseline(task_id))
            elif benchmark == "taubench":
                all_results.append(check_taubench_baseline(task_id, args.tau_sim))
                all_results.append(check_taubench_model_sample(task_id, args.tau_sim))
            elif benchmark == "mafbench":
                all_results.append(check_mafbench_baseline(task_id))
                all_results.append(check_harness_runtime_artifacts(benchmark, task_id))
            elif benchmark == "multiagentbench":
                all_results.append(check_multiagentbench_baseline(task_id))
                all_results.append(check_harness_runtime_artifacts(benchmark, task_id))

    summaries: dict[str, Any] = {}
    for benchmark in args.benchmarks:
        bench_rows = [r for r in all_results if r.benchmark == benchmark]
        # use first task as representative for summary
        first_task = SANITY_TASKS[benchmark][0]
        task_rows = [r for r in bench_rows if r.task_id == first_task]
        summaries[benchmark] = summarize_benchmark(task_rows)

    # AppWorld: scan a few tasks for any 100% official pass in existing outputs
    appworld_scan: list[dict[str, Any]] = []
    if "appworld" in args.benchmarks:
        adapter = AppWorldAdapter(malhtb_root=MALHTB_ROOT)
        root = Path(adapter.appworld_root)
        for tid in SANITY_TASKS["appworld"]:
            dbs = task_output_dbs_path(root, DEFAULT_EXPERIMENT_NAME, tid)
            if not dbs.is_dir():
                continue
            try:
                raw = invoke_official_evaluate_task(
                    task_id=tid,
                    appworld_project_root=MALHTB_ROOT / "appworld",
                    appworld_root=root,
                    experiment_name=DEFAULT_EXPERIMENT_NAME,
                    timeout_sec=90,
                )
                appworld_scan.append({"task_id": tid, **raw})
            except Exception as exc:
                appworld_scan.append({"task_id": tid, "error": str(exc)})

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmarks": args.benchmarks,
        "summaries": summaries,
        "appworld_official_scan": appworld_scan,
        "results": [asdict(r) for r in all_results],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "sanity_report.json"
    md_path = args.output_dir / "sanity_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for bench, summary in summaries.items():
        print(f"[{bench}] {summary['diagnosis']} -> {summary['recommendation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
