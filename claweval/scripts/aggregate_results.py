#!/usr/bin/env python3
"""Aggregate ClawEval batch_summary.json files from each split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    summaries: dict[str, object] = {}
    for path in sorted(args.input.glob("summary_*.json")):
        split = path.stem.replace("summary_", "")
        summaries[split] = json.loads(path.read_text(encoding="utf-8"))

    for path in sorted(args.input.glob("*/batch_summary.json")):
        split = path.parent.name
        if split not in summaries:
            summaries[split] = json.loads(path.read_text(encoding="utf-8"))

    payload = {"splits": summaries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
