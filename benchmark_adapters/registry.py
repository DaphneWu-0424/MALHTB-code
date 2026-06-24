"""Benchmark adapter registry."""

from __future__ import annotations

from benchmark_adapters.appworld_adapter import AppWorldAdapter
from benchmark_adapters.mafbench_adapter import MAFBenchAdapter
from benchmark_adapters.multiagentbench_adapter import MultiAgentBenchAdapter
from benchmark_adapters.taubench_adapter import TauBenchAdapter

ADAPTER_REGISTRY: dict[str, type] = {
    "appworld": AppWorldAdapter,
    "taubench": TauBenchAdapter,
    "multiagentbench": MultiAgentBenchAdapter,
    "mafbench": MAFBenchAdapter,
}


def get_adapter_class(name: str) -> type:
    if name not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown benchmark adapter: {name}")
    return ADAPTER_REGISTRY[name]
