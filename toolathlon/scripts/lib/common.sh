#!/usr/bin/env bash
# Shared configuration for MALHTB Toolathlon official evaluation harness.

set -euo pipefail

TOOLATHLON_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
REPO_DIR="${TOOLATHLON_ROOT}/repos/Toolathlon"
LOG_DIR="${TOOLATHLON_ROOT}/logs"
RESULTS_DIR="${TOOLATHLON_ROOT}/results"
CONFIG_DIR="${TOOLATHLON_ROOT}/configs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-toolathlon}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8335}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
OPENAI_API_BASE="${OPENAI_API_BASE:-${VLLM_API_BASE}}"

TOOLATHLON_OPENAI_API_KEY="${TOOLATHLON_OPENAI_API_KEY:-${OPENAI_API_KEY}}"
TOOLATHLON_OPENAI_BASE_URL="${TOOLATHLON_OPENAI_BASE_URL:-${VLLM_API_BASE}}"

TOOLATHLON_SERVER_HOST="${TOOLATHLON_SERVER_HOST:-47.253.6.47}"
TOOLATHLON_SERVER_PORT="${TOOLATHLON_SERVER_PORT:-8080}"
TOOLATHLON_WS_PROXY_PORT="${TOOLATHLON_WS_PROXY_PORT:-8081}"
TOOLATHLON_EVAL_MODE="${TOOLATHLON_EVAL_MODE:-public}"
TOOLATHLON_WORKERS="${TOOLATHLON_WORKERS:-4}"

export OPENAI_API_KEY OPENAI_API_BASE
export TOOLATHLON_OPENAI_API_KEY TOOLATHLON_OPENAI_BASE_URL
export VLLM_HOST VLLM_PORT VLLM_API_BASE CUDA_VISIBLE_DEVICES
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

# conda activate/deactivate hooks (gxx_linux-64) break under nounset on shell exit.
trap 'set +u' EXIT

activate_conda_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  set +u
  conda activate "${CONDA_ENV_NAME}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

require_conda_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${TOOLATHLON_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_repo() {
  if [[ ! -f "${REPO_DIR}/eval_client.py" ]]; then
    echo "Missing Toolathlon repo at ${REPO_DIR}. Run: ${TOOLATHLON_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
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
    # vLLM may fall back to the next port when the configured one is occupied.
    local alt_port
    for alt_port in 8336 8337 8320; do
      if [[ "${alt_port}" != "${VLLM_PORT}" ]] \
        && vllm_http_probe "http://${VLLM_HOST}:${alt_port}/health"; then
        export VLLM_PORT="${alt_port}"
        export VLLM_API_BASE="http://${VLLM_HOST}:${alt_port}/v1"
        export OPENAI_API_BASE="${VLLM_API_BASE}"
        export TOOLATHLON_OPENAI_BASE_URL="${VLLM_API_BASE}"
        echo "vLLM ready at ${VLLM_API_BASE} (detected on alternate port)"
        return 0
      fi
    done
    if (( i > 0 && i % 6 == 0 )); then
      echo "  still waiting ... ${i}/${retries} ($((i * interval))s elapsed)"
      if [[ -f "${VLLM_PID_FILE}" ]]; then
        local vpid
        vpid="$(cat "${VLLM_PID_FILE}")"
        if kill -0 "${vpid}" 2>/dev/null; then
          echo "  vLLM pid ${vpid} is alive; first start can take 5-10 minutes (torch.compile)"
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

vllm_http_probe() {
  local url="$1"
  python3 - <<'PY' "${url}"
import sys
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as resp:
        sys.exit(0 if 200 <= resp.status < 300 else 1)
except Exception:
    sys.exit(1)
PY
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

try_reuse_shared_vllm() {
  local port model_json
  for port in "${VLLM_PORT}" 8320 8335; do
    model_json="$(curl -sf "http://${VLLM_HOST}:${port}/v1/models" 2>/dev/null || true)"
    if [[ -n "${model_json}" ]] && echo "${model_json}" | grep -q "${SERVED_MODEL_NAME}"; then
      export VLLM_PORT="${port}"
      export VLLM_API_BASE="http://${VLLM_HOST}:${port}/v1"
      export OPENAI_API_BASE="${VLLM_API_BASE}"
      export TOOLATHLON_OPENAI_BASE_URL="${VLLM_API_BASE}"
      echo "Reusing existing vLLM at ${VLLM_API_BASE} (model ${SERVED_MODEL_NAME})"
      return 0
    fi
  done
  return 1
}

gpu_free_mib() {
  local gpu="${1:-${CUDA_VISIBLE_DEVICES%%,*}}"
  nvidia-smi -i "${gpu}" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | head -1
}

run_in_repo() {
  require_conda_env
  activate_conda_env
  require_repo
  cd "${REPO_DIR}"
  export TOOLATHLON_OPENAI_API_KEY TOOLATHLON_OPENAI_BASE_URL
  "$@"
}
