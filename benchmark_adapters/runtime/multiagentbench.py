"""MultiAgentBench / MARBLE harness runtime via official marble/main.py (subprocess)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import yaml

from benchmark_adapters.runtime.subprocess_bridge import run_python_script

MALHTB_ROOT = Path(__file__).resolve().parents[2]
MAB_ROOT = MALHTB_ROOT / "multiagentbench"
MARBLE_REPO = MAB_ROOT / "repos" / "MARBLE"
DEFAULT_MARBLE_ENV = "malhtb-multiagentbench"
DEFAULT_API_BASE = "http://127.0.0.1:8310/v1"
DEFAULT_MODEL = "Qwen3-4B-Thinking-2507"


def _run_settings(run_config: dict[str, Any] | None) -> tuple[str, str, str]:
    cfg = run_config or {}
    api_base = str(cfg.get("api_base") or DEFAULT_API_BASE)
    model = str(cfg.get("model") or DEFAULT_MODEL)
    run_id = str(cfg.get("run_id") or "unknown")
    return api_base, model, run_id


def _resolve_config_path(task: dict[str, Any]) -> Path:
    config_path = Path(str(task.get("config_path", "")))
    if config_path.is_file():
        return config_path
    task_id = str(task.get("task_id", "research/task_1"))
    if "/" in task_id:
        scenario, stem = task_id.split("/", 1)
    else:
        scenario = str(task.get("scenario", "research"))
        stem = task_id
    generated = MAB_ROOT / "configs_generated" / scenario / f"{stem}.yaml"
    if generated.is_file():
        return generated
    raise FileNotFoundError(f"MARBLE config not found for task {task_id}")


def _score_from_task_evaluation(task_eval: Any) -> float:
    if not isinstance(task_eval, dict):
        return 0.0
    numeric: list[float] = []
    for value in task_eval.values():
        if isinstance(value, (int, float)) and value > 0:
            numeric.append(float(value))
        elif isinstance(value, dict):
            for nested in value.values():
                if isinstance(nested, (int, float)) and nested > 0:
                    numeric.append(float(nested))
    if not numeric:
        return 0.0
    return max(0.0, min(1.0, sum(numeric) / len(numeric) / 5.0))


def _invoke_official_marble(
    task: dict[str, Any],
    *,
    run_config: dict[str, Any] | None,
    timeout_sec: int,
) -> dict[str, Any]:
    api_base, model, run_id = _run_settings(run_config)
    task_id = str(task.get("task_id", "unknown"))
    config_path = _resolve_config_path(task)
    output_root = MALHTB_ROOT / "results" / "harness_eval" / "marble_outputs" / run_id
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"{task_id.replace('/', '_')}.jsonl"
    runtime_config_path = output_root / f"{task_id.replace('/', '_')}.runtime.yaml"

    base_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(base_config, dict):
        raise ValueError(f"invalid MARBLE config: {config_path}")
    base_config.setdefault("output", {})["file_path"] = str(output_path)
    for agent in base_config.get("agents", []):
        if isinstance(agent, dict) and "llm" in agent:
            agent["llm"] = f"openai/{model}"
    runtime_config_path.write_text(yaml.safe_dump(base_config, allow_unicode=True), encoding="utf-8")

    script = textwrap.dedent(
        f"""
        import json
        import os
        import subprocess
        import sys

        marble_repo = {str(MARBLE_REPO)!r}
        config_path = {str(runtime_config_path)!r}
        output_path = {str(output_path)!r}
        task_id = {task_id!r}
        run_id = {run_id!r}

        os.environ["OPENAI_API_KEY"] = "EMPTY"
        os.environ["OPENAI_API_BASE"] = {api_base!r}
        os.environ["PYTHONPATH"] = marble_repo + os.pathsep + os.environ.get("PYTHONPATH", "")
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        for _docker_env_key in list(os.environ):
            if _docker_env_key.startswith("DOCKER_TLS") or _docker_env_key in (
                "DOCKER_CERT_PATH",
                "DOCKER_TLS_VERIFY",
            ):
                os.environ.pop(_docker_env_key, None)

        if output_path and os.path.isfile(output_path):
            os.remove(output_path)

        proc = subprocess.run(
            [sys.executable, "marble/main.py", "--config_path", config_path],
            cwd=marble_repo,
            capture_output=True,
            text=True,
        )

        last_row = {{}}
        if os.path.isfile(output_path):
            with open(output_path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        try:
                            last_row = json.loads(line)
                        except json.JSONDecodeError:
                            continue

        task_eval = last_row.get("task_evaluation", {{}})
        score = 0.0
        if isinstance(task_eval, dict):
            nums = []
            for value in task_eval.values():
                if isinstance(value, (int, float)) and value > 0:
                    nums.append(float(value))
                elif isinstance(value, dict):
                    for nested in value.values():
                        if isinstance(nested, (int, float)) and nested > 0:
                            nums.append(float(nested))
            if nums:
                score = max(0.0, min(1.0, sum(nums) / len(nums) / 5.0))

        success = proc.returncode == 0 and bool(task_eval)
        marble_result = {{
            "task_id": task_id,
            "run_id": run_id,
            "score": score,
            "final_score": score,
            "success": bool(success),
            "task_evaluation": task_eval,
            "source": "official_marble_subprocess",
            "returncode": proc.returncode,
        }}
        if proc.returncode != 0:
            marble_result["error"] = (proc.stderr or proc.stdout or "marble/main.py failed")[-2000:]

        print(json.dumps({{
            "ok": proc.returncode == 0,
            "marble_result": marble_result,
            "marble_output_path": output_path,
            "stdout_tail": (proc.stdout or "")[-1000:],
            "stderr_tail": (proc.stderr or "")[-1000:],
        }}))
        """
    ).strip()

    return run_python_script(env_name=DEFAULT_MARBLE_ENV, script=script, timeout_sec=timeout_sec)


def agent_step(
    task: dict[str, Any],
    *,
    message: str,
    artifacts: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = str(task.get("task_id", "unknown"))

    cached_result = artifacts.get("marble_result") if artifacts else None
    if (
        artifacts is not None
        and artifacts.get("marble_official_invoked")
        and isinstance(cached_result, dict)
        and cached_result.get("success")
    ):
        return {
            "ok": True,
            "benchmark": "multiagentbench",
            "task_id": task_id,
            "message": message,
            "cached": True,
            "source": "official_marble_subprocess",
            "marble_result": cached_result,
        }

    scenario = str(task.get("scenario") or (task_id.split("/", 1)[0] if "/" in task_id else "research"))
    timeout_sec = 3600 if scenario == "research" else 1800

    result = _invoke_official_marble(task, run_config=run_config, timeout_sec=timeout_sec)

    step_result = {
        "ok": bool(result.get("ok")),
        "benchmark": "multiagentbench",
        "task_id": task_id,
        "scenario": scenario,
        "message": message,
        "source": "official_marble_subprocess",
        "error": result.get("error"),
    }

    if artifacts is not None:
        if isinstance(result.get("marble_result"), dict):
            record_marble_artifacts(task, artifacts, result)
        else:
            record_marble_artifacts(
                task,
                artifacts,
                {
                    "marble_result": {
                        "task_id": task_id,
                        "score": 0.0,
                        "success": False,
                        "error": result.get("error", "official MARBLE subprocess failed"),
                        "source": "official_marble_subprocess",
                        "details": result,
                    },
                    "marble_output_path": None,
                },
            )

    step_result["marble_result"] = artifacts.get("marble_result") if artifacts else result.get("marble_result")
    return step_result


def record_marble_artifacts(task: dict[str, Any], artifacts: dict[str, Any], step_result: dict[str, Any]) -> None:
    marble_result = step_result.get("marble_result")
    if not isinstance(marble_result, dict):
        marble_result = {
            "task_id": task.get("task_id"),
            "score": 0.0,
            "success": False,
            "error": "missing marble_result from subprocess",
            "source": "official_marble_subprocess",
        }

    output_path = step_result.get("marble_output_path")
    if output_path:
        artifacts["marble_output_path"] = str(output_path)
    elif artifacts.get("marble_output_path"):
        output_path = artifacts["marble_output_path"]
    else:
        output_root = MALHTB_ROOT / "results" / "harness_eval" / "marble_outputs"
        output_root.mkdir(parents=True, exist_ok=True)
        output_path = output_root / f"{str(task.get('task_id', 'task')).replace('/', '_')}.json"
        Path(output_path).write_text(json.dumps(marble_result, indent=2), encoding="utf-8")
        artifacts["marble_output_path"] = str(output_path)

    artifacts["marble_result"] = marble_result
    if marble_result.get("success"):
        artifacts["marble_official_invoked"] = True
    else:
        artifacts.pop("marble_official_invoked", None)
