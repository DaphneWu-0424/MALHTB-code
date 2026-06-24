#!/usr/bin/env bash
# One-click MAFBench evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_mafbench_full_eval.sh
#   CUDA_VISIBLE_DEVICES=2 ./run_mafbench_full_eval.sh
#
# Runs only the official Multi-Agent Topology (coordination/topology) subset.
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MAFBENCH_ROOT}/configs/qwen3_4b_thinking.env"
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
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
fi

# shellcheck source=scripts/lib/common.sh
source "${MAFBENCH_ROOT}/scripts/lib/common.sh"

LOG_FILE="${LOG_DIR}/nohup_mafbench_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " MALHTB MAFBench evaluation (Multi-Agent Topology only)"
echo " Model: ${MODEL_PATH}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES}"
echo " Log:   ${LOG_FILE}"
echo "============================================================"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${MAFBENCH_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -d "${REPO_DIR}/single_agent" ]]; then
  bash "${MAFBENCH_ROOT}/scripts/setup_repos.sh"
fi

_run() {
  {
    echo ""
    echo "[$(date -Iseconds)] >>> $*"
    "$@"
    echo "[$(date -Iseconds)] <<< done: $*"
  } 2>&1 | tee -a "${LOG_FILE}"
}

_run bash "${MAFBENCH_ROOT}/scripts/start_vllm_server.sh"
_run bash "${MAFBENCH_ROOT}/scripts/run_topology_eval.sh"

echo "============================================================"
echo " MAFBench evaluation complete."
echo " Results: ${REPO_DIR}/results/"
echo " Log:     ${LOG_FILE}"
echo "============================================================"
