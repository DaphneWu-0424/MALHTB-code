#!/usr/bin/env bash
# One-click Toolathlon official evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_toolathlon_full_eval.sh
#   CUDA_VISIBLE_DEVICES=0 ./run_toolathlon_full_eval.sh
#   TOOLATHLON_EVAL_MODE=local CUDA_VISIBLE_DEVICES=0 ./run_toolathlon_full_eval.sh
set -euo pipefail

TOOLATHLON_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${TOOLATHLON_ROOT}/configs/qwen3_4b_thinking.env"
_PRESERVE_CUDA="${CUDA_VISIBLE_DEVICES:-}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
fi

if [[ -n "${_PRESERVE_CUDA}" ]]; then
  export CUDA_VISIBLE_DEVICES="${_PRESERVE_CUDA}"
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

# shellcheck source=scripts/lib/common.sh
source "${TOOLATHLON_ROOT}/scripts/lib/common.sh"

LOG_FILE="${LOG_DIR}/nohup_toolathlon_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " MALHTB Toolathlon official evaluation"
echo " Mode:  ${TOOLATHLON_EVAL_MODE}"
echo " Model: ${MODEL_PATH}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES}"
echo " Log:   ${LOG_FILE}"
echo "============================================================"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${TOOLATHLON_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -f "${REPO_DIR}/eval_client.py" ]]; then
  bash "${TOOLATHLON_ROOT}/scripts/setup_repos.sh"
fi

if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  bash "${TOOLATHLON_ROOT}/scripts/preflight.sh" || {
    echo "Preflight failed. Fix issues above or SKIP_PREFLIGHT=1 to force start."
    exit 1
  }
fi

_run() {
  {
    echo ""
    echo "[$(date -Iseconds)] >>> $*"
    "$@"
    echo "[$(date -Iseconds)] <<< done: $*"
  } 2>&1 | tee -a "${LOG_FILE}"
}

_run bash "${TOOLATHLON_ROOT}/scripts/start_vllm_server.sh"
_run bash "${TOOLATHLON_ROOT}/scripts/run_full_eval.sh"

echo "============================================================"
echo " Toolathlon evaluation complete."
echo " Results: ${RESULTS_DIR}/"
echo " Log:     ${LOG_FILE}"
echo "============================================================"
