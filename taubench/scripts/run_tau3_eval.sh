#!/usr/bin/env bash
# τ³-bench full text evaluation: retail + airline + telecom + banking_knowledge.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repos
activate_conda_env

if ! is_vllm_running; then
  "${SCRIPT_DIR}/start_vllm_server.sh"
fi

RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_tau3_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RESULTS_DIR}/tau3/${RUN_TAG}"
mkdir -p "${RUN_ROOT}"

export TAU2_DATA_DIR="${TAU2_REPO}/data"

DOMAINS=(retail airline telecom banking_knowledge)
for domain in "${DOMAINS[@]}"; do
  tau2_run_domain "${domain}" "${RUN_TAG}_${domain}"
  if [[ -d "${TAU2_REPO}/data/simulations/${RUN_TAG}_${domain}" ]]; then
    cp -a "${TAU2_REPO}/data/simulations/${RUN_TAG}_${domain}" "${RUN_ROOT}/${domain}"
  fi
done

python "${SCRIPT_DIR}/aggregate_results.py" --input "${RUN_ROOT}" --output "${RUN_ROOT}/summary.json"
echo "τ³ summary: ${RUN_ROOT}/summary.json"
