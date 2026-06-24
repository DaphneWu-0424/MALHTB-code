#!/usr/bin/env bash
# Shared configuration for MALHTB AppWorld evaluation harness.

set -euo pipefail

APPWORLD_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-${APPWORLD_PROJECT_DIR}/logs}"
APPWORLD_ROOT="${APPWORLD_ROOT:-${APPWORLD_PROJECT_DIR}/appworld_root}"

CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
APPWORLD_ENV_NAME="${APPWORLD_ENV_NAME:-malhtb-appworld}"
VLLM_ENV_NAME="${VLLM_ENV_NAME:-malhtb-taubench}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8123}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
# Optional: e.g. deepseek_r1 for Qwen3-Thinking served via vLLM
VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-deepseek_r1}"

mkdir -p "${LOG_DIR}" "${APPWORLD_ROOT}/experiments/outputs"

activate_appworld_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${APPWORLD_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  set +u
  conda activate "${APPWORLD_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

activate_vllm_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${VLLM_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  set +u
  conda activate "${VLLM_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

require_appworld_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${APPWORLD_ENV_NAME}" ]]; then
    echo "Conda env '${APPWORLD_ENV_NAME}' not found. Run: ${APPWORLD_PROJECT_DIR}/scripts/setup_env.sh"
    exit 1
  fi
}

require_vllm_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${VLLM_ENV_NAME}" ]]; then
    echo "Conda env '${VLLM_ENV_NAME}' not found (vLLM server)."
    echo "Create it with: ${CONDA_BASE%/}/../MALHTB/taubench/setup/create_conda_env.sh"
    echo "Or set VLLM_ENV_NAME to an existing env with vLLM 0.8.5+."
    exit 1
  fi
}

wait_for_vllm() {
  local retries="${1:-120}"
  local i=0
  while (( i < retries )); do
    if curl -sf "${VLLM_API_BASE}/models" >/dev/null 2>&1; then
      echo "vLLM ready at ${VLLM_API_BASE}"
      return 0
    fi
    sleep 5
    i=$((i + 1))
  done
  echo "Timed out waiting for vLLM at ${VLLM_API_BASE}"
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local vpid
    vpid="$(cat "${VLLM_PID_FILE}")"
    if ! kill -0 "${vpid}" 2>/dev/null; then
      echo "vLLM process ${vpid} is not running. Recent log output:"
      local latest_log
      latest_log="$(ls -t "${LOG_DIR}"/vllm_${SERVED_MODEL_NAME}_*.log 2>/dev/null | head -1)"
      if [[ -n "${latest_log}" && -f "${latest_log}" ]]; then
        tail -30 "${latest_log}"
      fi
    fi
  fi
  return 1
}

is_vllm_running() {
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  fi
  curl -sf "${VLLM_API_BASE}/models" >/dev/null 2>&1
}

export_appworld_runtime() {
  export APPWORLD_ROOT
  export MODEL_SERVER_URL="http://${VLLM_HOST}:${VLLM_PORT}"
  export SERVED_MODEL_NAME
  export NO_API_KEY="EMPTY"
  export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
  export PYTHONPATH="${APPWORLD_PROJECT_DIR}/vendor:${APPWORLD_PROJECT_DIR}:${PYTHONPATH:-}"
  export APPWORLD_EXPERIMENT_PROMPTS_PATH="${APPWORLD_PROJECT_DIR}/vendor/appworld_agents/prompts"
  export APPWORLD_EXPERIMENT_CONFIGS_PATH="${APPWORLD_PROJECT_DIR}/experiments/configs"
  export APPWORLD_EXPERIMENT_CODE_PATH="${APPWORLD_PROJECT_DIR}/vendor/appworld_agents/code"
  export HF_HOME="${HF_HOME:-/home/test/test12/.cache/huggingface}"
}
