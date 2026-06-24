#!/usr/bin/env python3
"""Generate per-task YAML configs for all MultiAgentBench scenarios."""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

SCENARIO_DEFAULTS: dict[str, dict[str, Any]] = {
    "research": {
        "coordinate_mode": "graph",
        "environment": {
            "max_iterations": 5,
            "name": "Research Collaboration Environment",
            "type": "Research",
        },
        "memory": {"type": "BaseMemory"},
        "output": {"format": "jsonl"},
    },
    "coding": {
        "coordinate_mode": "graph",
        "environment": {
            "max_iterations": 5,
            "name": "Coding Environment",
            "type": "Coding",
            "workspace_dir": "workspace",
        },
        "memory": {"type": "BaseMemory"},
        "output": {"format": "jsonl"},
    },
    "bargaining": {
        "coordinate_mode": "tree",
        "environment": {
            "max_iterations": 3,
            "name": "Bargaining Environment",
            "type": "WorldSimulation",
        },
        "memory": {"type": "BaseMemory"},
        "output": {"format": "jsonl"},
    },
    "database": {
        "coordinate_mode": "graph",
        "environment": {
            "max_iterations": 5,
            "name": "DB Simulation Environment",
            "type": "DB",
        },
        "memory": {"type": "BaseMemory"},
        "output": {"format": "json"},
    },
    "minecraft": {
        "coordinate_mode": "graph",
        "environment": {
            "max_iterations": 20,
            "name": "Minecraft Environment",
            "type": "Minecraft",
            "host": "localhost",
            "port": 25565,
        },
        "memory": {"type": "SharedMemory"},
        "output": {"format": "jsonl"},
    },
}


def fill_empty(data: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(data)
    if not out.get("coordinate_mode"):
        out["coordinate_mode"] = defaults["coordinate_mode"]
    if not out.get("llm"):
        out["llm"] = defaults["llm"]
    if not out.get("memory") or not out["memory"].get("type"):
        out["memory"] = defaults["memory"]
    env_default = defaults["environment"]
    env = out.setdefault("environment", {})
    for key, value in env_default.items():
        if env.get(key) in ("", None):
            env[key] = value
    out_default = defaults["output"]
    output = out.setdefault("output", {})
    for key, value in out_default.items():
        if output.get(key) in ("", None):
            output[key] = value
    metrics = out.setdefault("metrics", {})
    if isinstance(metrics.get("evaluate_llm"), str) and not metrics["evaluate_llm"]:
        metrics["evaluate_llm"] = defaults["evaluate_llm"]
    elif isinstance(metrics.get("evaluate_llm"), dict):
        metrics["evaluate_llm"].setdefault("model", defaults["evaluate_llm"])
        metrics["evaluate_llm"].setdefault("provider", "openai")
    elif "evaluate_llm" not in metrics or metrics["evaluate_llm"] in ("", None):
        metrics["evaluate_llm"] = defaults["evaluate_llm"]
    for agent in out.get("agents", []):
        if isinstance(agent, dict) and agent.get("llm") in ("", None):
            agent["llm"] = defaults["llm"]
    return out


def generate_scenario(
    scenario: str,
    input_file: Path,
    output_dir: Path,
    agent_llm: str,
    eval_llm: str,
    result_root: Path,
    model_slug: str,
    overrides: dict[str, Any] | None = None,
) -> int:
    defaults = deepcopy(SCENARIO_DEFAULTS[scenario])
    if overrides:
        for key, value in overrides.items():
            if key == "environment" and isinstance(value, dict):
                defaults["environment"].update(value)
            else:
                defaults[key] = value
    defaults["llm"] = agent_llm
    defaults["evaluate_llm"] = eval_llm

    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            data = fill_empty(data, defaults)
            task_id = data.get("task_id", count + 1)
            if scenario == "minecraft":
                data["environment"]["task_id"] = task_id
                data["environment"].setdefault("task_name", "test")
                data["environment"].setdefault(
                    "port", defaults["environment"].get("port", 25565)
                )
            output = data.setdefault("output", {})
            if scenario == "database":
                output["file_path"] = str(
                    result_root
                    / scenario
                    / model_slug
                    / f"task_{task_id}_RESULT.json"
                )
            else:
                output["file_path"] = str(
                    result_root
                    / scenario
                    / model_slug
                    / f"task_{task_id}_output.jsonl"
                )
            out_path = output_dir / f"task_{task_id}.yaml"
            with out_path.open("w", encoding="utf-8") as out_f:
                yaml.dump(data, out_f, allow_unicode=True, sort_keys=False)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--marble-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--agent-llm", required=True)
    parser.add_argument("--eval-llm", required=True)
    parser.add_argument("--model-slug", required=True)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIO_DEFAULTS))
    parser.add_argument("--research-coordinate-mode", default="graph")
    parser.add_argument("--research-max-iterations", type=int, default=5)
    parser.add_argument("--coding-coordinate-mode", default="graph")
    parser.add_argument("--coding-max-iterations", type=int, default=5)
    parser.add_argument("--bargaining-coordinate-mode", default="tree")
    parser.add_argument("--bargaining-max-iterations", type=int, default=3)
    parser.add_argument("--database-coordinate-mode", default="graph")
    parser.add_argument("--database-max-iterations", type=int, default=5)
    parser.add_argument("--minecraft-coordinate-mode", default="graph")
    parser.add_argument("--minecraft-max-iterations", type=int, default=20)
    parser.add_argument("--minecraft-host", default="localhost")
    parser.add_argument("--minecraft-port", type=int, default=25565)
    args = parser.parse_args()

    marble_root = Path(args.marble_root)
    output_root = Path(args.output_root)
    result_root = Path(args.result_root)
    result_root.mkdir(parents=True, exist_ok=True)

    override_map = {
        "research": {
            "coordinate_mode": args.research_coordinate_mode,
            "environment": {"max_iterations": args.research_max_iterations},
        },
        "coding": {
            "coordinate_mode": args.coding_coordinate_mode,
            "environment": {"max_iterations": args.coding_max_iterations},
        },
        "bargaining": {
            "coordinate_mode": args.bargaining_coordinate_mode,
            "environment": {"max_iterations": args.bargaining_max_iterations},
        },
        "database": {
            "coordinate_mode": args.database_coordinate_mode,
            "environment": {"max_iterations": args.database_max_iterations},
        },
        "minecraft": {
            "coordinate_mode": args.minecraft_coordinate_mode,
            "environment": {
                "max_iterations": args.minecraft_max_iterations,
                "host": args.minecraft_host,
                "port": args.minecraft_port,
            },
        },
    }

    total = 0
    for scenario in args.scenarios:
        input_file = (
            marble_root / "multiagentbench" / scenario / f"{scenario}_main.jsonl"
        )
        if not input_file.exists():
            raise FileNotFoundError(f"Missing benchmark jsonl: {input_file}")
        out_dir = output_root / scenario
        n = generate_scenario(
            scenario=scenario,
            input_file=input_file,
            output_dir=out_dir,
            agent_llm=args.agent_llm,
            eval_llm=args.eval_llm,
            result_root=result_root,
            model_slug=args.model_slug,
            overrides=override_map.get(scenario),
        )
        print(f"Generated {n} configs for {scenario} -> {out_dir}")
        total += n
    print(f"Total configs generated: {total}")


if __name__ == "__main__":
    main()
