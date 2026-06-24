"""Shared role prompt loading for all harness adapters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MALHTB_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=32)
def load_role_prompt(template_path: str, malhtb_root: str | None = None) -> str:
    """Load a role prompt template referenced by topology YAML."""
    root = Path(malhtb_root) if malhtb_root else MALHTB_ROOT
    path = root / template_path
    if not path.is_file():
        raise FileNotFoundError(f"Role prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def build_agent_system_prompt(
    *,
    agent_id: str,
    role: str,
    template_path: str,
    framework: str,
    topology_name: str,
    malhtb_root: str | None = None,
) -> str:
    """Compose the shared system prompt used by all three harness adapters."""
    role_prompt = load_role_prompt(template_path, malhtb_root)
    return (
        f"{role_prompt}\n\n"
        f"[harness={framework} topology={topology_name} agent_id={agent_id} role={role}]"
    )
