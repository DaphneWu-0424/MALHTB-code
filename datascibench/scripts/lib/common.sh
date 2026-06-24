#!/usr/bin/env bash
# Shared configuration for MALHTB DataSciBench official evaluation harness.

set -euo pipefail

DATASCIBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
REPO_DIR="${DATASCIBENCH_ROOT}/repos/DataSciBench"
LOG_DIR="${DATASCIBENCH_ROOT}/logs"
RESULTS_DIR="${DATASCIBENCH_ROOT}/results"
CONFIG_DIR="${DATASCIBENCH_ROOT}/configs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-datascibench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
METAGPT_CONFIG_NAME="${METAGPT_CONFIG_NAME:-qwen3_4b_thinking.yaml}"
DATASCIBENCH_MODEL_ID="${DATASCIBENCH_MODEL_ID:-${SERVED_MODEL_NAME}}"
DATASCIBENCH_MAX_RUNS="${DATASCIBENCH_MAX_RUNS:-3}"
METAGPT_CONFIG_ROOT="${METAGPT_CONFIG_ROOT:-${HOME}/.metagpt}"

apply_gpu_defaults() {
  local gpu_primary gpu_slug

  gpu_primary="${CUDA_VISIBLE_DEVICES%%,*}"
  gpu_slug="${CUDA_VISIBLE_DEVICES//,/_}"

  if [[ -z "${TENSOR_PARALLEL_SIZE}" ]]; then
    IFS=',' read -ra _gpus <<< "${CUDA_VISIBLE_DEVICES}"
    export TENSOR_PARALLEL_SIZE="${#_gpus[@]}"
  fi

  export VLLM_PORT="${VLLM_PORT:-$((8340 + gpu_primary))}"
  export VLLM_API_BASE="http://${VLLM_HOST}:${VLLM_PORT}/v1"
  export OPENAI_API_BASE="${OPENAI_API_BASE:-${VLLM_API_BASE}}"
  export VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_gpu${gpu_slug}.pid"
}

apply_gpu_defaults

export OPENAI_API_KEY OPENAI_API_BASE
export VLLM_HOST VLLM_PORT VLLM_API_BASE CUDA_VISIBLE_DEVICES TENSOR_PARALLEL_SIZE
export REPO_DIR DATASCIBENCH_MODEL_ID METAGPT_CONFIG_NAME
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export no_proxy="${no_proxy:-${NO_PROXY}}"

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}" "${METAGPT_CONFIG_ROOT}"

activate_conda_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  set +u
  conda activate "${CONDA_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

require_conda_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${DATASCIBENCH_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_repo() {
  if [[ ! -d "${REPO_DIR}/experiments" ]]; then
    echo "Missing DataSciBench repo at ${REPO_DIR}. Run: ${DATASCIBENCH_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
}

vllm_http_probe() {
  local url="$1"
  curl -sf --max-time 10 "${url}" >/dev/null 2>&1
}

wait_for_vllm() {
  local retries="${1:-360}"
  local interval="${2:-5}"
  local i=0
  local version_url="http://${VLLM_HOST}:${VLLM_PORT}/version"
  local models_url="${VLLM_API_BASE}/models"

  echo "Waiting for vLLM at ${VLLM_API_BASE} (up to $((retries * interval))s) ..."
  while (( i < retries )); do
    if vllm_http_probe "${version_url}" || vllm_http_probe "${models_url}"; then
      echo "vLLM ready at ${VLLM_API_BASE}"
      return 0
    fi
    if (( i > 0 && i % 6 == 0 )); then
      echo "  still waiting ... ${i}/${retries} ($((i * interval))s elapsed)"
      if [[ -f "${VLLM_PID_FILE}" ]]; then
        local pid
        pid="$(cat "${VLLM_PID_FILE}")"
        if ! kill -0 "${pid}" 2>/dev/null; then
          echo "  WARNING: vLLM pid ${pid} is no longer running"
          local latest_log
          latest_log="$(ls -t "${LOG_DIR}"/vllm_${SERVED_MODEL_NAME}_*.log 2>/dev/null | head -1)"
          if [[ -n "${latest_log}" && -f "${latest_log}" ]]; then
            echo "  Recent vLLM log tail (${latest_log}):"
            tail -5 "${latest_log}" || true
          fi
        fi
      fi
    fi
    sleep "${interval}"
    i=$((i + 1))
  done
  echo "Timed out waiting for vLLM at ${VLLM_API_BASE}"
  return 1
}

is_vllm_running() {
  local version_url="http://${VLLM_HOST}:${VLLM_PORT}/version"
  local models_url="${VLLM_API_BASE}/models"
  vllm_http_probe "${version_url}" || vllm_http_probe "${models_url}"
}

install_metagpt_config() {
  python3 "${DATASCIBENCH_ROOT}/scripts/apply_model_config.py"
}

run_in_repo() {
  require_conda_env
  activate_conda_env
  require_repo
  install_metagpt_config
  cd "${REPO_DIR}"
  "$@"
}

check_gpu_memory() {
  local min_free_mib="${1:-16384}"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  IFS=',' read -ra _gpus <<< "${CUDA_VISIBLE_DEVICES}"
  for _g in "${_gpus[@]}"; do
    local free_mib
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${_g}" 2>/dev/null | head -1 | tr -d ' ')"
    if [[ -n "${free_mib}" && "${free_mib}" -lt "${min_free_mib}" ]]; then
      echo "ERROR: GPU ${_g} only has ${free_mib} MiB free (need >= ${min_free_mib} MiB)."
      nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv -i "${_g}" 2>/dev/null || true
      return 1
    fi
  done
}
