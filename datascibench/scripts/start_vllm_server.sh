#!/usr/bin/env bash
# Start vLLM OpenAI-compatible server for Qwen3-Thinking DataSciBench agent eval.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
activate_conda_env

bash "${SCRIPT_DIR}/stop_vllm_server.sh" || true

if is_vllm_running; then
  echo "vLLM already running at ${VLLM_API_BASE}"
  exit 0
fi

check_gpu_memory 16384

export CUDA_VISIBLE_DEVICES
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "Starting vLLM on GPU ${CUDA_VISIBLE_DEVICES} (TP=${TENSOR_PARALLEL_SIZE}), port ${VLLM_PORT} ..."
nohup vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --trust-remote-code \
  >"${LOG_FILE}" 2>&1 &

echo $! >"${VLLM_PID_FILE}"
echo "vLLM pid=$(cat "${VLLM_PID_FILE}") log=${LOG_FILE}"
wait_for_vllm 360
