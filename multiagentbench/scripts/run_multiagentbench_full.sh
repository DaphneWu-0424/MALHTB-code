#!/usr/bin/env bash
# Run full MultiAgentBench evaluation across all official scenarios.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
activate_conda_env
require_marble_repo

bash "${SCRIPT_DIR}/start_vllm_server.sh"
bash "${SCRIPT_DIR}/generate_all_configs.sh"

for scenario in ${SCENARIOS}; do
  bash "${SCRIPT_DIR}/run_scenario_eval.sh" "${scenario}"
done

MODEL_SLUG="$(safe_model_slug)"
SUMMARY_FILE="${RESULTS_DIR}/summary_${MODEL_SLUG}.txt"

{
  echo "MultiAgentBench full evaluation summary"
  echo "Model: ${AGENT_LLM}"
  echo "Date: $(date -Iseconds)"
  echo "----------------------------------------"
  for scenario in ${SCENARIOS}; do
    result_dir="${RESULTS_DIR}/${scenario}/${MODEL_SLUG}"
    if [[ -d "${result_dir}" ]]; then
      count=$(find "${result_dir}" -type f | wc -l)
      echo "${scenario}: ${count} result files in ${result_dir}"
    else
      echo "${scenario}: (no results)"
    fi
  done
} | tee "${SUMMARY_FILE}"

echo "============================================================"
echo " MultiAgentBench full evaluation finished."
echo " Summary: ${SUMMARY_FILE}"
echo "============================================================"
