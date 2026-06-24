#!/usr/bin/env bash
# Start vLLM OpenAI-compatible server for MultiAgentBench agent/evaluator LLM calls.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

if is_vllm_running; then
  if vllm_supports_tool_choice; then
    echo "vLLM already running at ${VLLM_API_BASE} (tool calling enabled)"
    exit 0
  fi
  echo "vLLM at ${VLLM_API_BASE} lacks tool-choice support; restarting ..."
  stop_vllm_on_port
  sleep 2
fi

if [[ -f "${VLLM_PID_FILE}" ]]; then
  old_pid="$(cat "${VLLM_PID_FILE}")"
  if ! kill -0 "${old_pid}" 2>/dev/null; then
    rm -f "${VLLM_PID_FILE}"
  fi
fi

ensure_vllm_gpu_available

if is_port_in_use "${VLLM_PORT}"; then
  echo "Port ${VLLM_PORT} is in use; stopping existing listeners ..."
  stop_vllm_on_port
  sleep 2
  if is_port_in_use "${VLLM_PORT}"; then
    echo "Port ${VLLM_PORT} is still in use after cleanup. Set another VLLM_PORT or free the port."
    exit 1
  fi
fi

export CUDA_VISIBLE_DEVICES
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"
VLLM_STARTED=0

cleanup_on_exit() {
  local ec=$?
  if [[ "${VLLM_STARTED}" -eq 1 && "${ec}" -ne 0 ]]; then
    cleanup_started_vllm
  fi
  exit "${ec}"
}
trap cleanup_on_exit EXIT

echo "Starting vLLM via conda env '${VLLM_CONDA_ENV}' on GPU ${CUDA_VISIBLE_DEVICES}, port ${VLLM_PORT} ..."

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set +u
conda activate "${VLLM_CONDA_ENV}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

nohup vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser deepseek_r1 \
  --trust-remote-code \
  >"${LOG_FILE}" 2>&1 &

VLLM_STARTED=1
echo $! >"${VLLM_PID_FILE}"
echo "vLLM pid=$(cat "${VLLM_PID_FILE}") log=${LOG_FILE}"
wait_for_vllm 240
VLLM_STARTED=0
trap - EXIT
