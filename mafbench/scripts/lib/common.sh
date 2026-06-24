#!/usr/bin/env bash
# Shared configuration for MALHTB MAFBench evaluation harness.

set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
REPO_DIR="${MAFBENCH_ROOT}/repos/MAFBench"
LOG_DIR="${MAFBENCH_ROOT}/logs"
RESULTS_DIR="${MAFBENCH_ROOT}/results"
CONFIG_DIR="${MAFBENCH_ROOT}/configs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-mafbench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8320}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"

TOOLBENCH_PORT="${TOOLBENCH_PORT:-8080}"
TOOLBENCH_SERVER_URL="${TOOLBENCH_SERVER_URL:-http://127.0.0.1:${TOOLBENCH_PORT}/virtual}"
TOOLBENCH_PID_FILE="${LOG_DIR}/toolbench_server.pid"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"

OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
OPENAI_API_BASE="${OPENAI_API_BASE:-${VLLM_API_BASE}}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-${VLLM_API_BASE}}"
CREWAI_MEMORY_DIR="${CREWAI_MEMORY_DIR:-${MAFBENCH_ROOT}/.cache/crewai_memory}"

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export OPENAI_API_KEY OPENAI_API_BASE OPENAI_BASE_URL
export VLLM_HOST VLLM_PORT VLLM_API_BASE CUDA_VISIBLE_DEVICES

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}" "${CREWAI_MEMORY_DIR}"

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
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${MAFBENCH_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_repo() {
  if [[ ! -d "${REPO_DIR}/single_agent" ]]; then
    echo "Missing MAFBench repo at ${REPO_DIR}. Run: ${MAFBENCH_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
}

vllm_http_probe() {
  local url="$1"
  python3 - <<'PY' "${url}"
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as resp:
        sys.exit(0 if 200 <= resp.status < 300 else 1)
except Exception:
    sys.exit(1)
PY
}

wait_for_vllm() {
  local retries="${1:-180}"
  local interval="${2:-5}"
  local i=0
  local health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"
  local models_url="${VLLM_API_BASE}/models"

  echo "Waiting for vLLM at ${VLLM_API_BASE} (up to $((retries * interval))s) ..."
  while (( i < retries )); do
    if vllm_http_probe "${health_url}" || vllm_http_probe "${models_url}"; then
      echo "vLLM ready at ${VLLM_API_BASE}"
      return 0
    fi
    if (( i > 0 && i % 6 == 0 )); then
      echo "  still waiting ... ${i}/${retries} ($((i * interval))s elapsed)"
      if [[ -f "${VLLM_PID_FILE}" ]]; then
        local vpid
        vpid="$(cat "${VLLM_PID_FILE}")"
        if kill -0 "${vpid}" 2>/dev/null; then
          echo "  vLLM pid ${vpid} is alive; loading model can take several minutes"
        else
          echo "  vLLM pid ${vpid} is not running"
        fi
      fi
    fi
    sleep "${interval}"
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
    else
      echo "vLLM process ${vpid} is alive but HTTP probe failed on port ${VLLM_PORT}."
      echo "Check for port conflicts: fuser ${VLLM_PORT}/tcp"
    fi
  fi
  return 1
}

is_vllm_running() {
  local health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"
  local models_url="${VLLM_API_BASE}/models"
  if vllm_http_probe "${health_url}" || vllm_http_probe "${models_url}"; then
    return 0
  fi
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    rm -f "${VLLM_PID_FILE}"
  fi
  return 1
}

wait_for_toolbench_server() {
  local retries="${1:-60}"
  local i=0
  while (( i < retries )); do
    if curl -sf "http://127.0.0.1:${TOOLBENCH_PORT}/docs" >/dev/null 2>&1; then
      echo "StableToolBench server ready at ${TOOLBENCH_SERVER_URL}"
      return 0
    fi
    sleep 3
    ((i++))
  done
  echo "Timed out waiting for StableToolBench server on port ${TOOLBENCH_PORT}"
  return 1
}

is_toolbench_running() {
  if [[ -f "${TOOLBENCH_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${TOOLBENCH_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  fi
  curl -sf "http://127.0.0.1:${TOOLBENCH_PORT}/docs" >/dev/null 2>&1
}

run_in_repo() {
  require_conda_env
  activate_conda_env
  require_repo
  cd "${REPO_DIR}"
  python "${MAFBENCH_ROOT}/scripts/apply_model_config.py"
  python "$@"
}
