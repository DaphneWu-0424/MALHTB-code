#!/usr/bin/env bash
# Official DataSciBench generation phase: python -m experiments.run_examples
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_datascibench_$(date +%Y%m%d_%H%M%S)}"
export RUN_TAG
GEN_LOG="${LOG_DIR}/generation_${RUN_TAG}.log"

echo "========== DataSciBench generation (official run_examples) =========="
run_in_repo python -m experiments.run_examples \
  --config "${METAGPT_CONFIG_NAME}" \
  --max_runs "${DATASCIBENCH_MAX_RUNS}" \
  --skip_bcb \
  2>&1 | tee "${GEN_LOG}"

echo "${RUN_TAG}" > "${RESULTS_DIR}/.latest_run_tag"
echo "Generation log: ${GEN_LOG}"
