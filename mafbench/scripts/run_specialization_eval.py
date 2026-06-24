#!/usr/bin/env python3
"""
Specialization benchmark runner for available datasets (Utility, Wifi, EU-IT).

Runs role-based, planning, and expert-guided CrewAI conditions per dataset,
matching the MAFBench specialization experimental design. Yelp/Volkert are
skipped when CSV files are missing (as documented upstream).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from crewai import Agent, Crew, Process, Task, LLM
from dotenv import load_dotenv

MAFBENCH_ROOT = Path(__file__).resolve().parents[1]
REPO = MAFBENCH_ROOT / "repos" / "MAFBench"
SPEC_DIR = REPO / "single_agent" / "specialization"
RESULTS_DIR = REPO / "results" / "specialization"
MODEL = os.environ.get("SERVED_MODEL_NAME", "Qwen3-4B-Thinking-2507")

DATASETS = {
    "Utility": {
        "csv": "Utility.csv",
        "target": "CSRI",
        "task_type": "regression",
        "metric": "MAE",
    },
    "Wifi": {
        "csv": "WiFi.csv",
        "target": "TechCenter",
        "task_type": "binary classification",
        "metric": "Accuracy, Precision, Recall, F1-score",
    },
    "EU-IT": {
        "csv": "EU-IT_cleaned.csv",
        "target": "Position",
        "task_type": "multiclass classification",
        "metric": "Accuracy, Precision, Recall, F1-score",
    },
}

ROLES = {
    "no_role": "Answer the machine learning task directly.",
    "data_scientist": "You are a data scientist focused on reproducible ML pipelines.",
    "researcher": "You are a researcher who discovers patterns and validates experiments.",
    "engineer": "You are an engineer who builds reliable and efficient ML code.",
    "data_analyst": "You are a data analyst who interprets trends and relationships.",
}

CONDITIONS = ("role", "planning", "expert")


def _load_yaml_tasks() -> dict:
    import yaml

    with open(SPEC_DIR / "task.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _extract_metric(output: str, metric: str) -> float | None:
    if metric == "MAE":
        m = re.search(r"Mean Absolute Error:\s*([0-9.]+)", output, re.I)
        return float(m.group(1)) if m else None
    m = re.search(r"Accuracy:\s*([0-9.]+)", output, re.I)
    return float(m.group(1)) if m else None


def _run_generated_script(script_path: Path, cwd: Path) -> tuple[str, float | None, bool]:
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path.name)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=600,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        ok = proc.returncode == 0
        return output, None, ok
    except Exception as exc:
        return str(exc), None, False


def _build_task_description(
    dataset: str,
    meta: dict,
    role_key: str,
    condition: str,
) -> str:
    csv_name = meta["csv"]
    target = meta["target"]
    task_type = meta["task_type"]
    metric = meta["metric"]

    role_line = ROLES[role_key]
    base = (
        f"Load '{csv_name}' from the current working directory. "
        f"Target column: {target}. Task: {task_type}. "
        f"Train a model, evaluate on a hold-out test set, report {metric}."
    )

    if condition == "expert":
        base += (
            " Apply expert workflow: profile data, clean column names, impute missing values, "
            "encode categoricals, scale numerics, split 80/20, train, evaluate."
        )
    elif condition == "planning":
        base += " First write a short step-by-step plan, then produce runnable Python code."
    else:
        base += f" {role_line}"

    return base


def _run_one(
    dataset: str,
    meta: dict,
    role_key: str,
    condition: str,
    llm: LLM,
    out_dir: Path,
) -> dict:
    ds_dir = SPEC_DIR / dataset
    if not (ds_dir / meta["csv"]).exists():
        return {"skipped": True, "reason": f"missing {meta['csv']}"}

    desc = _build_task_description(dataset, meta, role_key, condition)
    script_name = f"{dataset}_{role_key}_{condition}.py"
    script_path = out_dir / script_name

    agent = Agent(
        role=role_key.replace("_", " ").title(),
        goal="Generate executable Python for the ML task.",
        backstory=ROLES[role_key],
        llm=llm,
        verbose=True,
    )
    task = Task(
        description=desc,
        expected_output=(
            f"A single runnable Python script that loads '{meta['csv']}', "
            f"trains a model for target '{meta['target']}', and prints evaluation metrics."
        ),
        agent=agent,
        output_file=str(script_path),
    )
    crew_kwargs = {"agents": [agent], "tasks": [task], "process": Process.sequential, "verbose": True}
    if condition == "planning":
        crew_kwargs["planning"] = True

    t0 = time.time()
    Crew(**crew_kwargs).kickoff()
    gen_time = time.time() - t0

    if not script_path.exists():
        return {"success": False, "error": "code generation failed", "gen_time": gen_time}

    output, metric_val, exec_ok = _run_generated_script(script_path, ds_dir)
    if metric_val is None:
        metric_val = _extract_metric(output, meta["metric"])

    return {
        "success": exec_ok,
        "metric": metric_val,
        "gen_time_sec": gen_time,
        "script": str(script_path.relative_to(REPO)),
        "output_tail": output[-2000:],
    }


def main() -> None:
    load_dotenv(REPO / ".env")
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))

    api_key = os.getenv("OPENAI_API_KEY", "EMPTY")
    base_url = os.getenv("OPENAI_API_BASE")
    llm = LLM(model=MODEL, api_key=api_key, base_url=base_url, temperature=0.1)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = SPEC_DIR / "generated" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"model": MODEL, "run_id": run_id, "results": []}

    for dataset, meta in DATASETS.items():
        for role_key in ROLES:
            for condition in CONDITIONS:
                tag = f"{dataset}/{role_key}/{condition}"
                print(f"\n=== Specialization: {tag} ===")
                try:
                    result = _run_one(dataset, meta, role_key, condition, llm, out_dir)
                except Exception as exc:
                    result = {"success": False, "error": str(exc)}
                entry = {
                    "dataset": dataset,
                    "role": role_key,
                    "condition": condition,
                    **result,
                }
                summary["results"].append(entry)
                print(json.dumps(entry, indent=2)[:500])

    out_file = RESULTS_DIR / f"specialization_{MODEL.replace('/', '_')}_{run_id}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved specialization results → {out_file}")


if __name__ == "__main__":
    main()
