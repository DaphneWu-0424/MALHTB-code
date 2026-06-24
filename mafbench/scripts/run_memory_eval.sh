#!/usr/bin/env bash
# Memory benchmarks — MemoryAgentBench across framework adapters
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MEMORY_MODULES=(
  single_agent.memory.crewai_test
  single_agent.memory.langgraph_test
  single_agent.memory.openaiSDK_test
  single_agent.memory.agno_test
  single_agent.memory.autogen_chromadb_test
)

for mod in "${MEMORY_MODULES[@]}"; do
  echo "========== MAFBench: Memory (${mod}) =========="
  run_in_repo -m "${mod}"
done
