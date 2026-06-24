#!/usr/bin/env python3
"""Run an AppWorld experiment using the official simplified agent runner."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def vendor_root() -> Path:
    return project_root() / "vendor"


def appworld_root() -> Path:
    return Path(os.environ.get("APPWORLD_ROOT", project_root() / "appworld_root"))


def setup_paths() -> None:
    root = project_root()
    vendor = vendor_root()
    for path in (root, vendor):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from malhtb_appworld.compat import install as install_compat

    install_compat()

    aw_root = appworld_root()
    aw_root.mkdir(parents=True, exist_ok=True)
    os.environ["APPWORLD_ROOT"] = str(aw_root)

    prompts = vendor / "appworld_agents" / "prompts"
    configs = root / "experiments" / "configs"
    code = vendor / "appworld_agents" / "code"
    os.environ.setdefault("APPWORLD_EXPERIMENT_PROMPTS_PATH", str(prompts))
    os.environ.setdefault("APPWORLD_EXPERIMENT_CONFIGS_PATH", str(configs))
    os.environ.setdefault("APPWORLD_EXPERIMENT_CODE_PATH", str(code))
    os.environ.setdefault("NO_API_KEY", "EMPTY")
    os.environ.setdefault("OPENAI_API_KEY", os.environ["NO_API_KEY"])


def load_experiment_config(config_path: Path) -> tuple[str, dict]:
    from appworld.common.utils import jsonnet_load

    raw = jsonnet_load(str(config_path))
    runner_type = raw.pop("type")
    runner_config = raw.pop("config")
    raw.pop("metadata", None)
    if raw:
        raise ValueError(f"Unexpected keys in experiment config: {raw.keys()}")
    if runner_type != "simplified":
        raise ValueError(f"Unsupported runner type: {runner_type}")
    configs_root = project_root() / "experiments" / "configs"
    experiment_name = config_path.resolve().relative_to(configs_root.resolve()).with_suffix("").as_posix()
    return experiment_name, runner_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AppWorld benchmark experiment")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment .jsonnet config",
    )
    parser.add_argument(
        "--task-id",
        default=None,
        help="Run a single task id instead of the full dataset split",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=1,
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--process-index",
        type=int,
        default=0,
        help="Worker index when using multiple processes",
    )
    args = parser.parse_args()

    setup_paths()
    from appworld import update_root
    from appworld_agents.code.simplified.run import run_experiment

    update_root(str(appworld_root()))
    config_path = Path(args.config).resolve()
    experiment_name, runner_config = load_experiment_config(config_path)
    run_experiment(
        experiment_name=experiment_name,
        runner_config=runner_config,
        task_id=args.task_id,
        num_processes=args.num_processes,
        process_index=args.process_index,
    )


if __name__ == "__main__":
    main()
