"""Paths and metadata for official harness repos under mafbench/repos/."""

from __future__ import annotations

from pathlib import Path

MALHTB_ROOT = Path(__file__).resolve().parents[1]
MAFBENCH_ROOT = MALHTB_ROOT / "mafbench"
REPOS_ROOT = MAFBENCH_ROOT / "repos"

OFFICIAL_HARNESSES: dict[str, dict[str, str]] = {
    "claw-eval": {
        "repo_dir": "claw-eval",
        "upstream": "https://github.com/claw-eval/claw-eval",
        "kind": "agent_eval",
    },
    "claw-swe-bench": {
        "repo_dir": "claw-swe-bench",
        "upstream": "https://github.com/opensquilla/claw-swe-bench",
        "kind": "swe_eval",
    },
    "wildclawbench": {
        "repo_dir": "WildClawBench",
        "upstream": "https://github.com/InternLM/WildClawBench",
        "kind": "agent_eval",
    },
    "harness-audit": {
        "repo_dir": "everything-claude-code",
        "upstream": "https://github.com/affaan-m/everything-claude-code",
        "kind": "repo_audit",
    },
    "harness-bench": {
        "repo_dir": "harness-bench",
        "upstream": "https://github.com/Qihoo360/harness-bench",
        "kind": "agent_eval",
    },
    "hal-harness": {
        "repo_dir": "hal-harness",
        "upstream": "https://github.com/princeton-pli/hal-harness",
        "kind": "unified_eval",
    },
}


def repo_path(harness: str) -> Path:
    meta = OFFICIAL_HARNESSES.get(harness)
    if meta is None:
        raise KeyError(f"Unknown harness: {harness}")
    return REPOS_ROOT / meta["repo_dir"]


def list_harness_names() -> list[str]:
    return list(OFFICIAL_HARNESSES)
