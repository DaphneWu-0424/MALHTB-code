#!/usr/bin/env python3
"""Evaluate completed AppWorld experiment outputs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def appworld_root() -> Path:
    return Path(os.environ.get("APPWORLD_ROOT", project_root() / "appworld_root"))


def setup_paths() -> None:
    root = project_root()
    vendor = root / "vendor"
    for path in (root, vendor):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from malhtb_appworld.compat import install as install_compat

    install_compat()
    os.environ["APPWORLD_ROOT"] = str(appworld_root())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AppWorld experiment outputs")
    parser.add_argument("experiment_name", help="Experiment name (config path without .jsonnet)")
    parser.add_argument("dataset_name", choices=["test_normal", "test_challenge"])
    args = parser.parse_args()

    setup_paths()
    from appworld import update_root
    from appworld.evaluator import evaluate_dataset

    update_root(str(appworld_root()))
    evaluate_dataset(
        experiment_name=args.experiment_name,
        dataset_name=args.dataset_name,
        suppress_errors=True,
        include_details=True,
        aggregate_only=False,
        save_reports=True,
        print_report=True,
    )


if __name__ == "__main__":
    main()
