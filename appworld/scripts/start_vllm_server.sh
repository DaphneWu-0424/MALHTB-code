#!/usr/bin/env bash
# Start vLLM OpenAI-compatible server (uses malhtb-taubench env; AppWorld agent stays in malhtb-appworld).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_vllm_env
activate_vllm_env

if is_vllm_running; then
  echo "vLLM already running at ${VLLM_API_BASE}"
  exit 0
fi

if [[ -f "${VLLM_PID_FILE}" ]]; then
  old_pid="$(cat "${VLLM_PID_FILE}")"
  if ! kill -0 "${old_pid}" 2>/dev/null; then
    rm -f "${VLLM_PID_FILE}"
  fi
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path not found: ${MODEL_PATH}"
  exit 1
fi

export CUDA_VISIBLE_DEVICES
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"

VLLM_EXTRA_ARGS=()
if [[ -n "${VLLM_REASONING_PARSER:-}" ]]; then
  VLLM_EXTRA_ARGS+=(--reasoning-parser "${VLLM_REASONING_PARSER}")
fi

echo "Starting vLLM (env=${VLLM_ENV_NAME}) on GPU ${CUDA_VISIBLE_DEVICES}, port ${VLLM_PORT} ..."
echo "  tensor_parallel=${TENSOR_PARALLEL_SIZE} max_model_len=${MAX_MODEL_LEN} gpu_mem_util=${GPU_MEMORY_UTILIZATION}"
nohup vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --trust-remote-code \
  "${VLLM_EXTRA_ARGS[@]}" \
  >"${LOG_FILE}" 2>&1 &

echo $! >"${VLLM_PID_FILE}"
echo "vLLM pid=$(cat "${VLLM_PID_FILE}") log=${LOG_FILE}"
wait_for_vllm 180
