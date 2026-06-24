#!/usr/bin/env bash
# Planning benchmarks — CrewAI (NoPlan + Crew-Plan) and Direct-LLM-Plan
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

echo "========== MAFBench: Planning / Reasoning (CrewAI) =========="
run_in_repo -m single_agent.reasoning.crewai_test

echo "========== MAFBench: Planning / Reasoning (Direct LLM) =========="
run_in_repo -m single_agent.reasoning.direct_llm_planning_test
