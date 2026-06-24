"""Official harness adapters (vendored repos under mafbench/repos/)."""

from harnesses.base import HarnessAdapter, HarnessRunResult
from harnesses.harness_audit_adapter import HarnessAuditAdapter
from harnesses.repo_registry import OFFICIAL_HARNESSES, list_harness_names, repo_path
from harnesses.shared_adapter import SharedTopologyAdapter

__all__ = [
    "HarnessAdapter",
    "HarnessAuditAdapter",
    "HarnessRunResult",
    "OFFICIAL_HARNESSES",
    "SharedTopologyAdapter",
    "get_harness_adapter",
    "list_harness_names",
    "repo_path",
]


def get_harness_adapter(name: str) -> HarnessAdapter:
    if name == "harness-audit":
        return HarnessAuditAdapter()
    if name in OFFICIAL_HARNESSES:
        return SharedTopologyAdapter(name)
    known = ", ".join(sorted(OFFICIAL_HARNESSES))
    raise KeyError(f"Unknown harness '{name}'. Known: {known}")
