#!/usr/bin/env bash
# Start vLLM OpenAI-compatible server for Qwen3-Thinking MAFBench evaluation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
activate_conda_env

# Stop stale MAFBench vLLM before starting (avoids port/GPU orphans).
bash "${SCRIPT_DIR}/stop_vllm_server.sh" || true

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

export CUDA_VISIBLE_DEVICES
mkdir -p "${LOG_DIR}"

# Fail fast if target GPU lacks free memory (~8GB needed for Qwen3-4B)
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_idx="${CUDA_VISIBLE_DEVICES%%,*}"
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${gpu_idx}" 2>/dev/null | head -1 | tr -d ' ')"
  if [[ -n "${free_mib}" && "${free_mib}" -lt 16384 ]]; then
    echo "ERROR: GPU ${gpu_idx} only has ${free_mib} MiB free (need >= 16384 MiB for Qwen3-4B vLLM)."
    echo "Free the GPU or set CUDA_VISIBLE_DEVICES to an idle device before running MAFBench."
    nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv 2>/dev/null || true
    exit 1
  fi
fi

LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "Starting vLLM on GPU ${CUDA_VISIBLE_DEVICES}, port ${VLLM_PORT} ..."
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
wait_for_vllm 180
