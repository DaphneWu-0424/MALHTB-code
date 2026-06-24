"""Real Tau-Bench environment interaction via tau2-bench (subprocess)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

from benchmark_adapters.runtime.subprocess_bridge import run_python_script

MALHTB_ROOT = Path(__file__).resolve().parents[2]
TAUBENCH_ROOT = MALHTB_ROOT / "taubench"
TAU2_REPO = TAUBENCH_ROOT / "repos" / "tau2-bench"
DEFAULT_TAU_ENV = "malhtb-taubench"
DEFAULT_API_BASE = "http://127.0.0.1:8200/v1"
DEFAULT_MODEL = "Qwen3-4B-Thinking-2507"

# Harness smoke aliases mapped to real tau2 retail tasks.
SMOKE_TASK_MAP = {
    "tau3_smoke_0": ("retail", 0),
    "tau3_smoke_1": ("retail", 1),
}


def resolve_tau_task(task: dict[str, Any]) -> tuple[str, int]:
    task_id = str(task.get("task_id", "unknown"))
    if task_id in SMOKE_TASK_MAP:
        return SMOKE_TASK_MAP[task_id]
    domain = str(task.get("domain", "retail"))
    if "/" in task_id:
        domain_part, index_part = task_id.split("/", 1)
        if index_part.isdigit():
            return domain_part, int(index_part)
    if task_id.isdigit():
        return domain, int(task_id)
    return domain, 0


def _run_settings(task: dict[str, Any], run_config: dict[str, Any] | None) -> tuple[str, str, str]:
    cfg = run_config or {}
    api_base = str(cfg.get("api_base") or DEFAULT_API_BASE)
    model = str(cfg.get("model") or DEFAULT_MODEL)
    run_id = str(cfg.get("run_id") or "unknown")
    return api_base, model, run_id


def _load_official_task(task: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(str(task.get("repo_root", TAU2_REPO)))
    domain, index = resolve_tau_task(task)
    tasks_file = repo_root / "data" / "tau2" / "domains" / domain / "tasks.json"
    if not tasks_file.is_file():
        raise FileNotFoundError(f"Tau-Bench tasks file not found: {tasks_file}")
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    if index >= len(tasks):
        raise IndexError(f"Tau-Bench task index {index} out of range for domain {domain}")
    task_obj = tasks[index]
    return {
        "domain": domain,
        "index": index,
        "official_task_id": str(task_obj.get("id", index)),
        "task_obj": task_obj,
    }


def _invoke_official_tau2(
    task: dict[str, Any],
    *,
    action: str,
    run_config: dict[str, Any] | None,
    timeout_sec: int,
) -> dict[str, Any]:
    api_base, model, run_id = _run_settings(task, run_config)
    loaded = _load_official_task(task)
    domain = loaded["domain"]
    official_task_id = loaded["official_task_id"]
    task_id = str(task.get("task_id", "unknown"))
    output_dir = MALHTB_ROOT / "results" / "harness_eval" / "tau_outputs" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    save_to = output_dir / f"{task_id.replace('/', '_')}.json"

    llm = f"openai/{model}"
    agent_args = {
        "api_key": "EMPTY",
        "api_base": api_base,
        "base_url": api_base,
        "temperature": 0.0,
        "num_retries": 0,
    }
    user_args = dict(agent_args)

    script = textwrap.dedent(
        f"""
        import json
        import os
        import subprocess
        import sys

        taubench_root = {str(TAUBENCH_ROOT)!r}
        tau2_repo = {str(TAU2_REPO)!r}
        save_to = {str(save_to)!r}
        domain = {domain!r}
        official_task_id = {official_task_id!r}
        task_id = {task_id!r}
        run_id = {run_id!r}
        llm = {llm!r}
        agent_args = {json.dumps(agent_args)}
        user_args = {json.dumps(user_args)}

        os.environ["OPENAI_API_KEY"] = "EMPTY"
        os.environ["OPENAI_API_BASE"] = {api_base!r}
        os.environ["OPENAI_BASE_URL"] = {api_base!r}
        os.environ["TAU2_DATA_DIR"] = os.path.join(tau2_repo, "data")
        os.environ["MALHTB_EVAL_LLM"] = llm
        os.environ["MALHTB_EVAL_LLM_ARGS"] = json.dumps(agent_args)
        os.environ["AGENT_LLM_ARGS"] = json.dumps(agent_args)
        os.environ["USER_LLM_ARGS"] = json.dumps(user_args)

        runner = os.path.join(taubench_root, "scripts", "tau2_with_local_config.py")
        cmd = [
            sys.executable,
            runner,
            "run",
            "--domain", domain,
            "--agent-llm", llm,
            "--user-llm", llm,
            "--agent-llm-args", json.dumps(agent_args),
            "--user-llm-args", json.dumps(user_args),
            "--task-ids", official_task_id,
            "--num-trials", "1",
            "--task-split-name", "base",
            "--max-concurrency", "1",
            "--max-steps", "200",
            "--seed", "300",
            "--save-to", save_to,
            "--log-level", "INFO",
        ]

        proc = subprocess.run(cmd, cwd=taubench_root, capture_output=True, text=True)

        def _resolve_results_path(path):
            candidates = [path, os.path.join(path, "results.json")]
            if os.path.isdir(path):
                for name in sorted(os.listdir(path)):
                    nested = os.path.join(path, name, "results.json")
                    if os.path.isfile(nested):
                        candidates.append(nested)
            for candidate in candidates:
                if os.path.isfile(candidate):
                    return candidate
            return None

        reward = None
        success = False
        infra_error = None
        results_path = _resolve_results_path(save_to)
        if results_path:
            data = json.loads(open(results_path, encoding="utf-8").read())
            for sim in data.get("simulations", []):
                if str(sim.get("task_id")) != str(official_task_id):
                    continue
                reward_info = sim.get("reward_info") or {{}}
                trial_reward = reward_info.get("reward")
                if trial_reward is None:
                    if sim.get("termination_reason") == "infrastructure_error":
                        info = sim.get("info") or {{}}
                        infra_error = info.get("error") or infra_error
                    continue
                trial_reward = float(trial_reward)
                if reward is None or trial_reward > reward:
                    reward = trial_reward
            if reward is not None:
                success = reward >= 1.0

        tau_result = {{
            "domain": domain,
            "task_index": {loaded["index"]},
            "task_id": task_id,
            "official_task_id": official_task_id,
            "reward": reward,
            "success": bool(success),
            "action": {action!r},
            "source": "official_tau2_subprocess",
            "returncode": proc.returncode,
            "save_to": save_to,
            "results_path": results_path,
        }}
        if proc.returncode != 0 and reward is None:
            tau_result["error"] = (proc.stderr or proc.stdout or "tau2 run failed")[-2000:]
        elif infra_error and reward is None:
            tau_result["error"] = str(infra_error)[-2000:]

        print(json.dumps({{
            "ok": proc.returncode == 0 or reward is not None,
            "tau_result": tau_result,
            "tau_result_path": results_path or save_to,
            "stdout_tail": (proc.stdout or "")[-1000:],
            "stderr_tail": (proc.stderr or "")[-1000:],
        }}))
        """
    ).strip()

    return run_python_script(env_name=DEFAULT_TAU_ENV, script=script, timeout_sec=timeout_sec)


def env_step(
    task: dict[str, Any],
    action: str,
    *,
    artifacts: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run official tau2 simulation for the harness task and record reward."""
    task_id = str(task.get("task_id", "unknown"))

    if artifacts is not None and artifacts.get("tau_official_invoked"):
        cached = artifacts.get("tau_result", {})
        return {
            "ok": True,
            "benchmark": "taubench",
            "task_id": task_id,
            "action": action,
            "cached": True,
            "source": "official_tau2_subprocess",
            **cached,
        }

    try:
        loaded = _load_official_task(task)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "action": action}

    timeout_sec = 3600
    result = _invoke_official_tau2(task, action=action, run_config=run_config, timeout_sec=timeout_sec)

    step_result: dict[str, Any] = {
        "ok": bool(result.get("ok")),
        "benchmark": "taubench",
        "task_id": task_id,
        "domain": loaded["domain"],
        "task_index": loaded["index"],
        "official_task_id": loaded["official_task_id"],
        "instruction_preview": str(
            loaded["task_obj"].get("instruction")
            or loaded["task_obj"].get("description")
            or loaded["task_obj"].get("purpose")
        )[:500],
        "action": action,
        "source": "official_tau2_subprocess",
        "error": result.get("error"),
    }

    if isinstance(result.get("tau_result"), dict):
        step_result.update(result["tau_result"])

    if artifacts is not None:
        tau_payload = result.get("tau_result") if isinstance(result.get("tau_result"), dict) else step_result
        record_tau_artifacts(
            task,
            artifacts,
            {
                "tau_result": tau_payload,
                "tau_result_path": result.get("tau_result_path"),
            },
        )

    return step_result


def record_tau_artifacts(task: dict[str, Any], artifacts: dict[str, Any], step_result: dict[str, Any]) -> None:
    domain, index = resolve_tau_task(task)
    tau_result = step_result.get("tau_result")
    if not isinstance(tau_result, dict):
        tau_result = {
            "domain": domain,
            "task_index": index,
            "task_id": task.get("task_id"),
            "official_task_id": step_result.get("official_task_id"),
            "reward": step_result.get("reward"),
            "success": step_result.get("success"),
            "action": step_result.get("action"),
            "source": step_result.get("source", "official_tau2_subprocess"),
            "error": step_result.get("error"),
        }

    result_path = step_result.get("tau_result_path")
    if result_path:
        artifacts["tau_result_path"] = str(result_path)

    artifacts["tau_result"] = tau_result
    artifacts["tau_official_invoked"] = True
