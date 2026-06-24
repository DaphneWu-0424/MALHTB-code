#!/usr/bin/env bash
# Shared configuration for MALHTB MultiAgentBench / MARBLE harness.

set -euo pipefail

MAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
MARBLE_REPO="${MAB_ROOT}/repos/MARBLE"
MARBLE_DIR="${MARBLE_REPO}/marble"
LOG_DIR="${MAB_ROOT}/logs"
RESULTS_DIR="${MAB_ROOT}/results"
CONFIG_DIR="${MAB_ROOT}/configs"
GENERATED_CONFIG_DIR="${MAB_ROOT}/configs_generated"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-multiagentbench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
AGENT_LLM="${AGENT_LLM:-openai/${SERVED_MODEL_NAME}}"
EVAL_LLM="${EVAL_LLM:-openai/${SERVED_MODEL_NAME}}"

VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8310}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"
LLM_API_KEY="${LLM_API_KEY:-EMPTY}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"

RESEARCH_COORDINATE_MODE="${RESEARCH_COORDINATE_MODE:-graph}"
RESEARCH_MAX_ITERATIONS="${RESEARCH_MAX_ITERATIONS:-5}"
CODING_COORDINATE_MODE="${CODING_COORDINATE_MODE:-graph}"
CODING_MAX_ITERATIONS="${CODING_MAX_ITERATIONS:-5}"
BARGAINING_COORDINATE_MODE="${BARGAINING_COORDINATE_MODE:-tree}"
BARGAINING_MAX_ITERATIONS="${BARGAINING_MAX_ITERATIONS:-3}"
DATABASE_COORDINATE_MODE="${DATABASE_COORDINATE_MODE:-graph}"
DATABASE_MAX_ITERATIONS="${DATABASE_MAX_ITERATIONS:-5}"
MINECRAFT_COORDINATE_MODE="${MINECRAFT_COORDINATE_MODE:-graph}"
MINECRAFT_MAX_ITERATIONS="${MINECRAFT_MAX_ITERATIONS:-20}"

SCENARIOS="${SCENARIOS:-research coding bargaining database minecraft}"
SKIP_MINECRAFT_IF_UNAVAILABLE="${SKIP_MINECRAFT_IF_UNAVAILABLE:-1}"
MINECRAFT_HOST="${MINECRAFT_HOST:-localhost}"
MINECRAFT_PORT="${MINECRAFT_PORT:-25565}"

VLLM_CONDA_ENV="${VLLM_CONDA_ENV:-malhtb-taubench}"

export OPENAI_API_KEY="${LLM_API_KEY}"
export OPENAI_API_BASE="${VLLM_API_BASE}"
export PYTHONPATH="${MARBLE_REPO}:${PYTHONPATH:-}"

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}" "${GENERATED_CONFIG_DIR}"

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
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${MAB_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_marble_repo() {
  if [[ ! -f "${MARBLE_DIR}/main.py" ]]; then
    echo "Missing MARBLE repo at ${MARBLE_REPO}. Run: ${MAB_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
}

wait_for_vllm() {
  local retries="${1:-180}"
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
    else
      echo "vLLM process ${vpid} is still running but not responding on ${VLLM_API_BASE}"
      echo "Check whether the server bound a different port (see vLLM log)."
    fi
  fi
  return 1
}

is_vllm_running() {
  if curl -sf "${VLLM_API_BASE}/models" >/dev/null 2>&1; then
    return 0
  fi
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 1
    fi
    rm -f "${VLLM_PID_FILE}"
  fi
  return 1
}

vllm_supports_tool_choice() {
  local probe_response
  probe_response="$(curl -s --max-time 8 "${VLLM_API_BASE}/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer ${LLM_API_KEY}" \
    -d "{\"model\":\"${SERVED_MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"noop\",\"description\":\"noop\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}],\"tool_choice\":\"auto\",\"max_tokens\":1}" 2>/dev/null || true)"
  if [[ -z "${probe_response}" ]]; then
    return 1
  fi
  if echo "${probe_response}" | grep -q 'enable-auto-tool-choice'; then
    return 1
  fi
  if echo "${probe_response}" | grep -q '"choices"'; then
    return 0
  fi
  return 1
}

stop_vllm_on_port() {
  local pids
  pids="$(pgrep -f "vllm serve.*--port ${VLLM_PORT}" 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    echo "Stopping existing vLLM on port ${VLLM_PORT}: ${pids}"
    kill -TERM ${pids} 2>/dev/null || true
    sleep 2
    kill -9 ${pids} 2>/dev/null || true
  fi
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${VLLM_PORT}/tcp" 2>/dev/null || true
  fi
  cleanup_started_vllm
}

_cleanup_single_gpu() {
  local gpu="$1"
  local pids
  pids="$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' || true)"
  if [[ -z "${pids}" ]]; then
    return 0
  fi
  echo "Cleaning stale GPU ${gpu} compute processes: ${pids}"
  for pid in ${pids}; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 3
  for pid in ${pids}; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
  done
}

cleanup_vllm_on_gpu() {
  local gpu_list="${CUDA_VISIBLE_DEVICES}"
  local gpu
  IFS=',' read -ra gpus <<< "${gpu_list}"
  for gpu in "${gpus[@]}"; do
    _cleanup_single_gpu "${gpu}"
  done
  pkill -9 -f "vllm serve.*--port ${VLLM_PORT}" 2>/dev/null || true
}

ensure_vllm_gpu_available() {
  local gpu_list="${CUDA_VISIBLE_DEVICES}"
  local gpu used
  IFS=',' read -ra gpus <<< "${gpu_list}"
  for gpu in "${gpus[@]}"; do
    used="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    if [[ -z "${used}" ]]; then
      echo "WARNING: cannot query GPU ${gpu} memory; continuing"
      continue
    fi
    if (( used > 8192 )); then
      echo "GPU ${gpu} has ${used} MiB used before vLLM start; cleaning ..."
      cleanup_vllm_on_gpu
      sleep 2
      used="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
      if (( used > 8192 )); then
        echo "ERROR: GPU ${gpu} still has ${used} MiB used after cleanup."
        echo "Free GPU ${gpu} manually (nvidia-smi) or use another CUDA_VISIBLE_DEVICES."
        exit 1
      fi
      echo "GPU ${gpu} is free (${used} MiB used)."
    fi
  done
}

is_port_in_use() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -tln | grep -q ":${port} "
    return $?
  fi
  if command -v netstat >/dev/null 2>&1; then
    netstat -tln | grep -q ":${port} "
    return $?
  fi
  curl -sf --max-time 2 "http://${VLLM_HOST}:${port}/v1/models" >/dev/null 2>&1
}

cleanup_started_vllm() {
  if [[ ! -f "${VLLM_PID_FILE}" ]]; then
    return 0
  fi
  local pid
  pid="$(cat "${VLLM_PID_FILE}")"
  if kill -0 "${pid}" 2>/dev/null; then
    echo "Stopping vLLM pid=${pid} after startup failure ..."
    kill "${pid}" 2>/dev/null || true
    sleep 2
    kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${VLLM_PID_FILE}"
}

minecraft_server_available() {
  timeout 2 bash -c "echo >/dev/tcp/${MINECRAFT_HOST}/${MINECRAFT_PORT}" 2>/dev/null
}

safe_model_slug() {
  echo "${SERVED_MODEL_NAME}" | tr '/:' '__'
}
