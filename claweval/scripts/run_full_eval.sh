#!/usr/bin/env bash
# Full official ClawEval evaluation: general + multimodal + multi_turn (Pass^3).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repo
require_judge_key
activate_conda_env

if [[ -f "${CONFIG_DIR}/claweval.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_DIR}/claweval.env"
  set +a
fi

if ! is_vllm_running; then
  bash "${SCRIPT_DIR}/start_vllm_server.sh"
fi

# Official sandbox smoke (installs deps, validates sandbox server)
if [[ "${CLAWEVAL_SKIP_SANDBOX_TEST:-0}" != "1" && "${CLAWEVAL_USE_SANDBOX}" == "1" ]]; then
  echo "Running official sandbox setup check ..."
  cd "${REPO_DIR}"
  bash scripts/test_sandbox.sh
fi

export RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_claweval_$(date +%Y%m%d_%H%M%S)}"

for split in general multimodal multi_turn; do
  bash "${SCRIPT_DIR}/run_split_eval.sh" "${split}"
done

python "${SCRIPT_DIR}/aggregate_results.py" --input "${RESULTS_DIR}/${RUN_TAG}" --output "${RESULTS_DIR}/${RUN_TAG}/summary.json"
echo "ClawEval summary: ${RESULTS_DIR}/${RUN_TAG}/summary.json"
