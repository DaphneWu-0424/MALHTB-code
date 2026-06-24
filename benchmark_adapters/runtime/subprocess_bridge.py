"""Run benchmark code in dedicated conda environments."""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path
from typing import Any

DEFAULT_CONDA_BASE = Path(os.environ.get("CONDA_BASE", "/home/test/test12/miniforge3"))


def conda_python(env_name: str) -> Path:
    path = DEFAULT_CONDA_BASE / "envs" / env_name / "bin" / "python"
    if not path.is_file():
        raise FileNotFoundError(f"Conda env python not found: {path}")
    return path


def run_python_script(
    *,
    env_name: str,
    script: str,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Execute a Python script in another conda env and parse JSON from stdout."""
    proc = subprocess.run(
        [str(conda_python(env_name)), "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        message = proc.stderr.strip() or proc.stdout.strip() or "subprocess failed"
        return {"ok": False, "error": message, "returncode": proc.returncode}

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return {"ok": False, "error": "empty subprocess output"}
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"invalid json output: {exc}", "raw": lines[-1]}
    if isinstance(payload, dict):
        payload.setdefault("ok", True)
    return payload


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
