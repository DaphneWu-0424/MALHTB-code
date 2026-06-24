"""Benchmark adapters that bridge existing MALHTB benchmark suites."""

from benchmark_adapters.appworld_adapter import AppWorldAdapter, AppWorldBenchmarkAdapter
from benchmark_adapters.base import BaseBenchmarkAdapter, BenchmarkAdapter
from benchmark_adapters.mafbench_adapter import MAFBenchAdapter, MAFBenchBenchmarkAdapter
from benchmark_adapters.multiagentbench_adapter import MultiAgentBenchAdapter
from benchmark_adapters.registry import ADAPTER_REGISTRY, get_adapter_class
from benchmark_adapters.taubench_adapter import TauBenchAdapter, TauBenchBenchmarkAdapter

__all__ = [
    "ADAPTER_REGISTRY",
    "AppWorldAdapter",
    "AppWorldBenchmarkAdapter",
    "BaseBenchmarkAdapter",
    "BenchmarkAdapter",
    "MAFBenchAdapter",
    "MAFBenchBenchmarkAdapter",
    "MultiAgentBenchAdapter",
    "TauBenchAdapter",
    "TauBenchBenchmarkAdapter",
    "get_adapter_class",
]
