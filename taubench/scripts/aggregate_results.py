#!/usr/bin/env python3
"""Aggregate τ²/τ³ tau2 simulation results into a single summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tau2.data_model.simulation import Results
from tau2.metrics.agent_metrics import compute_metrics


def find_results_json(domain_dir: Path) -> Path | None:
    direct = domain_dir / "results.json"
    if direct.is_file():
        return direct
    nested = list(domain_dir.rglob("results.json"))
    if nested:
        return nested[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Run root with per-domain subdirs")
    parser.add_argument("--output", type=Path, required=True, help="Output summary JSON path")
    args = parser.parse_args()

    summary: dict = {"domains": {}, "overall": {}}
    pass_1_values: list[float] = []

    for domain_dir in sorted(args.input.iterdir()):
        if not domain_dir.is_dir():
            continue
        results_path = find_results_json(domain_dir)
        if results_path is None:
            continue
        results = Results.load(results_path)
        metrics = compute_metrics(results)
        domain_name = domain_dir.name
        pass_hat = metrics.pass_hat_ks
        pass_1 = pass_hat.get(1, metrics.avg_reward)
        pass_1_values.append(pass_1)
        summary["domains"][domain_name] = {
            "results_path": str(results_path),
            "avg_reward": metrics.avg_reward,
            "pass_hat_ks": pass_hat,
            "total_tasks": metrics.total_tasks,
            "total_simulations": metrics.total_simulations,
            "avg_agent_cost": metrics.avg_agent_cost,
        }

    if pass_1_values:
        summary["overall"] = {
            "mean_pass_1": sum(pass_1_values) / len(pass_1_values),
            "domain_count": len(pass_1_values),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
