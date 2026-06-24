#!/usr/bin/env bash
# Start a dedicated vLLM server for one harness (Plan B: GPU0/1/2 + port 8350/8360/8370).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

activate_vllm_env

if is_vllm_running; then
  if vllm_supports_tool_choice; then
    echo "vLLM already running at ${VLLM_API_BASE} (harness=${HARNESS_NAME})"
    exit 0
  fi
  echo "vLLM at ${VLLM_API_BASE} lacks tool-choice support; restarting (harness=${HARNESS_NAME}) ..."
  stop_stale_vllm
fi

stop_stale_vllm

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES
LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_${HARNESS_NAME}_gpu${CUDA_VISIBLE_DEVICES}_$(date +%Y%m%d_%H%M%S).log"

echo "Starting vLLM for harness=${HARNESS_NAME} GPU=${CUDA_VISIBLE_DEVICES} port=${VLLM_PORT} timeout=${VLLM_WAIT_TIMEOUT_SEC}s ..."
nohup vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --trust-remote-code \
  >"${LOG_FILE}" 2>&1 &

echo $! >"${VLLM_PID_FILE}"
echo "vLLM pid=$(cat "${VLLM_PID_FILE}") log=${LOG_FILE}"
wait_for_vllm "${VLLM_WAIT_TIMEOUT_SEC}"
