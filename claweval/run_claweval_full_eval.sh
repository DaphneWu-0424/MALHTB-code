#!/usr/bin/env bash
# One-click full ClawEval official evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_claweval_full_eval.sh
#   CUDA_VISIBLE_DEVICES=0 ./run_claweval_full_eval.sh
#
# Prerequisites:
#   - Docker (for --sandbox official evaluation)
#   - configs/claweval.env with JUDGE_API_KEY (official grader API)
set -euo pipefail

CLAWEVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CLAWEVAL_ROOT}/configs/qwen3_4b_thinking.env"
_PRESERVE_CUDA="${CUDA_VISIBLE_DEVICES:-}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
fi

if [[ -f "${CLAWEVAL_ROOT}/configs/claweval.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CLAWEVAL_ROOT}/configs/claweval.env"
  set +a
fi

if [[ -n "${_PRESERVE_CUDA}" ]]; then
  export CUDA_VISIBLE_DEVICES="${_PRESERVE_CUDA}"
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

# shellcheck source=scripts/lib/common.sh
source "${CLAWEVAL_ROOT}/scripts/lib/common.sh"

LOG_FILE="${LOG_DIR}/nohup_claweval_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " MALHTB ClawEval official evaluation (Pass^3, all splits)"
echo " Model: ${MODEL_PATH}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES}"
echo " Log:   ${LOG_FILE}"
echo "============================================================"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${CLAWEVAL_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -d "${REPO_DIR}/src/claw_eval" ]]; then
  bash "${CLAWEVAL_ROOT}/scripts/setup_repos.sh"
fi

_run() {
  {
    echo ""
    echo "[$(date -Iseconds)] >>> $*"
    "$@"
    echo "[$(date -Iseconds)] <<< done: $*"
  } 2>&1 | tee -a "${LOG_FILE}"
}

_run bash "${CLAWEVAL_ROOT}/scripts/run_full_eval.sh"

echo "============================================================"
echo " ClawEval evaluation complete."
echo " Results: ${RESULTS_DIR}/"
echo " Log:     ${LOG_FILE}"
echo "============================================================"
