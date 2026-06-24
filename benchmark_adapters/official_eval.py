"""Read-only bridges to original benchmark evaluators (no upstream modification)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from malhtb_core.evaluator import EvaluationResult


def _task_id(task: dict[str, Any]) -> str:
    return str(task.get("task_id", "unknown"))


def evaluate_appworld(task: dict[str, Any], artifacts: dict[str, Any]) -> EvaluationResult:
    """Read official AppWorld task evaluation output if present."""
    tid = _task_id(task)
    eval_report = artifacts.get("appworld_eval") or artifacts.get("evaluation_report")
    if isinstance(eval_report, dict):
        success = eval_report.get("success")
        if success is None:
            success = eval_report.get("passed")
        score = eval_report.get("score")
        if score is None and success is not None:
            score = 1.0 if success else 0.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_appworld_eval"},
            raw=eval_report,
        )

    report_path = artifacts.get("appworld_eval_path")
    if report_path and Path(str(report_path)).is_file():
        raw = json.loads(Path(str(report_path)).read_text(encoding="utf-8"))
        success = raw.get("success", raw.get("passed"))
        score = raw.get("score")
        if score is None and success is not None:
            score = 1.0 if success else 0.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_appworld_eval_path", "path": str(report_path)},
            raw=raw,
        )

    return EvaluationResult(
        task_id=tid,
        passed=None,
        score=None,
        details={"error": "missing official AppWorld evaluation artifacts"},
    )


def evaluate_taubench(task: dict[str, Any], artifacts: dict[str, Any]) -> EvaluationResult:
    """Read official Tau-Bench run result if present."""
    tid = _task_id(task)
    raw = artifacts.get("tau_result") or artifacts.get("official_result")
    if isinstance(raw, dict):
        reward = raw.get("reward", raw.get("score"))
        success = raw.get("success")
        if success is None and reward is not None:
            success = float(reward) >= 1.0
        score = float(reward) if reward is not None else None
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=score,
            details={"source": "official_taubench_result"},
            raw=raw,
        )

    result_path = artifacts.get("tau_result_path")
    if result_path and Path(str(result_path)).is_file():
        raw = json.loads(Path(str(result_path)).read_text(encoding="utf-8"))
        reward = raw.get("reward", raw.get("score"))
        success = raw.get("success")
        if success is None and reward is not None:
            success = float(reward) >= 1.0
        score = float(reward) if reward is not None else None
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=score,
            details={"source": "official_taubench_result_path", "path": str(result_path)},
            raw=raw,
        )

    return EvaluationResult(
        task_id=tid,
        passed=None,
        score=None,
        details={"error": "missing official Tau-Bench evaluation artifacts"},
    )


def evaluate_multiagentbench(task: dict[str, Any], artifacts: dict[str, Any]) -> EvaluationResult:
    """Read official MultiAgentBench output json/jsonl if present."""
    tid = _task_id(task)
    raw = artifacts.get("marble_result") or artifacts.get("official_result")
    if isinstance(raw, dict):
        score = raw.get("score", raw.get("final_score"))
        success = raw.get("success", raw.get("passed"))
        if success is None and score is not None:
            success = float(score) >= 1.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_multiagentbench_result"},
            raw=raw,
        )

    output_path = artifacts.get("output_path") or artifacts.get("marble_output_path")
    if output_path and Path(str(output_path)).is_file():
        path = Path(str(output_path))
        if path.suffix == ".jsonl":
            last = None
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    last = json.loads(line)
            raw = last or {}
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
        score = raw.get("score", raw.get("final_score"))
        success = raw.get("success", raw.get("passed"))
        if success is None and score is not None:
            success = float(score) >= 1.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_multiagentbench_output", "path": str(output_path)},
            raw=raw,
        )

    return EvaluationResult(
        task_id=tid,
        passed=None,
        score=None,
        details={"error": "missing official MultiAgentBench evaluation artifacts"},
    )


def evaluate_mafbench(task: dict[str, Any], artifacts: dict[str, Any]) -> EvaluationResult:
    """Read official MAFBench result json if present."""
    tid = _task_id(task)
    raw = artifacts.get("maf_result") or artifacts.get("official_result")
    if isinstance(raw, dict):
        score = raw.get("accuracy", raw.get("score"))
        success = raw.get("success", raw.get("passed"))
        if success is None and score is not None:
            success = float(score) >= 1.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_mafbench_result"},
            raw=raw,
        )

    result_path = artifacts.get("maf_result_path")
    if result_path and Path(str(result_path)).is_file():
        raw = json.loads(Path(str(result_path)).read_text(encoding="utf-8"))
        score = raw.get("accuracy", raw.get("score"))
        success = raw.get("success", raw.get("passed"))
        if success is None and score is not None:
            success = float(score) >= 1.0
        return EvaluationResult(
            task_id=tid,
            passed=success if success is None else bool(success),
            score=float(score) if score is not None else None,
            details={"source": "official_mafbench_result_path", "path": str(result_path)},
            raw=raw,
        )

    return EvaluationResult(
        task_id=tid,
        passed=None,
        score=None,
        details={"error": "missing official MAFBench evaluation artifacts"},
    )


OFFICIAL_EVALUATORS = {
    "appworld": evaluate_appworld,
    "taubench": evaluate_taubench,
    "multiagentbench": evaluate_multiagentbench,
    "mafbench": evaluate_mafbench,
}
