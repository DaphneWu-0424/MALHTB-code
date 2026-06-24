#!/usr/bin/env bash
# One-click DataSciBench official evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_datascibench_full_eval.sh
#   CUDA_VISIBLE_DEVICES=2,3 ./run_datascibench_full_eval.sh
set -euo pipefail

DATASCIBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${DATASCIBENCH_ROOT}/configs/qwen3_4b_thinking.env"
_PRESERVE_CUDA="${CUDA_VISIBLE_DEVICES:-}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
fi

if [[ -n "${_PRESERVE_CUDA}" ]]; then
  export CUDA_VISIBLE_DEVICES="${_PRESERVE_CUDA}"
fi

# shellcheck source=scripts/lib/common.sh
source "${DATASCIBENCH_ROOT}/scripts/lib/common.sh"
apply_gpu_defaults

LOG_FILE="${LOG_DIR}/${DATASCIBENCH_EVAL_LOG:-nohup_datascibench_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " MALHTB DataSciBench official evaluation"
echo " Model: ${MODEL_PATH}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES} (TP=${TENSOR_PARALLEL_SIZE})"
echo " vLLM:  ${VLLM_API_BASE}"
echo " Log:   ${LOG_FILE}"
echo "============================================================"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${DATASCIBENCH_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -d "${REPO_DIR}/experiments" ]]; then
  bash "${DATASCIBENCH_ROOT}/scripts/setup_repos.sh"
fi

_run() {
  {
    echo ""
    echo "[$(date -Iseconds)] >>> $*"
    "$@"
    echo "[$(date -Iseconds)] <<< done: $*"
  } 2>&1 | tee -a "${LOG_FILE}"
}

_run bash "${DATASCIBENCH_ROOT}/scripts/run_full_eval.sh"

echo "============================================================"
echo " DataSciBench evaluation complete."
echo " Results: ${RESULTS_DIR}/"
echo " Log:     ${LOG_FILE}"
echo "============================================================"
