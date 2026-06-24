"""MAFBench harness runtime via official upstream runners (subprocess)."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from benchmark_adapters.runtime.subprocess_bridge import run_python_script

MALHTB_ROOT = Path(__file__).resolve().parents[2]
MAFBENCH_ROOT = MALHTB_ROOT / "mafbench"
MAFBENCH_REPO = MAFBENCH_ROOT / "repos" / "MAFBench"
DEFAULT_MAF_ENV = "malhtb-mafbench"
DEFAULT_API_BASE = "http://127.0.0.1:8320/v1"
DEFAULT_MODEL = "Qwen3-4B-Thinking-2507"


def _mode_for_task(task_id: str) -> str:
    if "direct_llm" in task_id:
        return "direct_llm"
    if "crew_csqa" in task_id:
        return "crew_csqa"
    return "direct_llm"


def _run_settings(task: dict[str, Any], run_config: dict[str, Any] | None) -> tuple[str, str, str]:
    cfg = run_config or {}
    api_base = str(cfg.get("api_base") or DEFAULT_API_BASE)
    model = str(cfg.get("model") or DEFAULT_MODEL)
    run_id = str(cfg.get("run_id") or "unknown")
    return api_base, model, run_id


def _invoke_official_mafbench(
    task: dict[str, Any],
    *,
    mode: str,
    prompt: str,
    run_config: dict[str, Any] | None,
    timeout_sec: int,
) -> dict[str, Any]:
    api_base, model, run_id = _run_settings(task, run_config)
    task_id = str(task.get("task_id", "unknown"))
    repo_root = Path(str(task.get("repo_root", MAFBENCH_REPO)))
    if not repo_root.is_dir():
        repo_root = MAFBENCH_REPO

    script = textwrap.dedent(
        f"""
        import json
        import os
        import re
        import sys
        import time
        from pathlib import Path

        mafbench_root = Path({str(MAFBENCH_ROOT)!r})
        repo_root = Path({str(repo_root)!r})
        sys.path.insert(0, str(mafbench_root / "scripts"))
        sys.path.insert(0, str(repo_root))

        os.environ["OPENAI_API_KEY"] = "EMPTY"
        os.environ["OPENAI_API_BASE"] = {api_base!r}
        os.environ["OPENAI_BASE_URL"] = {api_base!r}
        os.environ["SERVED_MODEL_NAME"] = {model!r}

        import apply_model_config

        apply_model_config.main()

        mode = {mode!r}
        prompt = {prompt!r}
        task_id = {task_id!r}
        run_id = {run_id!r}

        def _strip_thinking(text: str) -> str:
            think_open = chr(60) + "think" + chr(62)
            think_close = chr(60) + "/" + "think" + chr(62)
            pattern = re.escape(think_open) + r"[\\s\\S]*?" + re.escape(think_close)
            text = re.sub(pattern, "", str(text), flags=re.IGNORECASE)
            return text.strip()

        def _direct_llm_success(answer: str) -> bool:
            answer = _strip_thinking(answer)
            lines = [line.strip() for line in answer.splitlines() if line.strip()]
            final = lines[-1] if lines else answer
            digits = re.findall(r"\\d+", final)
            if digits and digits[-1] == "4":
                return True
            if re.search(r"(?:^|[^\\d])4(?:[^\\d]|$)", final):
                return True
            return final.strip() == "4"

        maf_result = {{
            "task_id": task_id,
            "run_id": run_id,
            "mode": mode,
            "source": "official_mafbench_subprocess",
        }}

        if mode == "direct_llm":
            from single_agent.framework_overhead.direct_llm import DirectLLMRunner, QUESTION

            question = QUESTION
            runner = DirectLLMRunner(model="openai/" + {model!r})
            raw = runner.run(question)
            if isinstance(raw, tuple) and raw:
                answer = str(raw[0])
            elif isinstance(raw, (list, tuple)):
                answer = str(raw[0]) if raw else ""
            else:
                answer = str(raw)
            success = _direct_llm_success(answer)
            answer = _strip_thinking(answer)
            maf_result.update(
                {{
                    "accuracy": 1.0 if success else 0.0,
                    "success": bool(success),
                    "answer": answer[:500],
                    "question": question,
                }}
            )
        elif mode == "crew_csqa":
            from benchmarks.csqa import CSQABenchmark
            from single_agent.reasoning.config import CONFIG
            from single_agent.reasoning.crew_csqa import SingleAgentCrewCSQA

            CONFIG["planning"] = False
            CONFIG["llm"] = {model!r}
            bench = CSQABenchmark(split="validation", n=1)
            if not bench.questions:
                raise RuntimeError("CSQA benchmark returned no questions")
            question = bench.questions[0]
            crew = SingleAgentCrewCSQA().crew()
            started = time.perf_counter()
            result = crew.kickoff(inputs={{"question": question.question, "planning": False}})
            elapsed = time.perf_counter() - started
            pred = _strip_thinking(str(result)).strip().lower()[:1]
            gold = str(question.gold).strip().lower()[:1]
            success = pred == gold and pred != ""
            maf_result.update(
                {{
                    "accuracy": 1.0 if success else 0.0,
                    "success": bool(success),
                    "gold": gold,
                    "pred": pred,
                    "question_preview": question.question[:300],
                    "elapsed_sec": elapsed,
                }}
            )
        else:
            raise ValueError(f"unsupported MAFBench harness mode: {{mode}}")

        print(json.dumps({{"ok": True, "maf_result": maf_result}}))
        """
    ).strip()

    return run_python_script(env_name=DEFAULT_MAF_ENV, script=script, timeout_sec=timeout_sec)


def tool_invoke(
    task: dict[str, Any],
    *,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args = arguments or {}
    task_id = str(task.get("task_id", "unknown"))

    if artifacts is not None and artifacts.get("maf_official_invoked"):
        cached = artifacts.get("maf_result", {})
        return {
            "ok": True,
            "benchmark": "mafbench",
            "task_id": task_id,
            "tool_name": tool_name,
            "cached": True,
            "source": "official_mafbench_subprocess",
            "maf_result": cached,
        }

    mode = _mode_for_task(task_id)
    prompt = str(args.get("prompt") or args.get("message") or "")
    if mode == "direct_llm":
        prompt = ""
    timeout_sec = 900 if mode == "crew_csqa" else 180

    result = _invoke_official_mafbench(
        task,
        mode=mode,
        prompt=prompt,
        run_config=run_config,
        timeout_sec=timeout_sec,
    )

    if artifacts is not None:
        if result.get("ok") and isinstance(result.get("maf_result"), dict):
            record_maf_artifacts(task, artifacts, result)
        else:
            artifacts["maf_result"] = {
                "task_id": task_id,
                "accuracy": 0.0,
                "success": False,
                "error": result.get("error", "official MAFBench subprocess failed"),
                "source": "official_mafbench_subprocess",
                "details": result,
            }
            artifacts["maf_official_invoked"] = True

    return {
        "ok": bool(result.get("ok")),
        "benchmark": "mafbench",
        "task_id": task_id,
        "tool_name": tool_name,
        "mode": mode,
        "source": "official_mafbench_subprocess",
        "error": result.get("error"),
        "maf_result": artifacts.get("maf_result") if artifacts else result.get("maf_result"),
    }


def record_maf_artifacts(task: dict[str, Any], artifacts: dict[str, Any], invoke_result: dict[str, Any]) -> None:
    maf_result = invoke_result.get("maf_result")
    if not isinstance(maf_result, dict):
        maf_result = {
            "task_id": task.get("task_id"),
            "accuracy": 0.0,
            "success": False,
            "error": "missing maf_result from subprocess",
            "source": "official_mafbench_subprocess",
        }
    artifacts["maf_result"] = maf_result
    artifacts["maf_official_invoked"] = True
