#!/usr/bin/env bash
# Shared settings for harness-eval dedicated vLLM servers (Plan B).

set -euo pipefail

MALHTB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_DIR="${LOG_DIR:-${MALHTB_ROOT}/logs/harness_eval}"

CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
VLLM_ENV_NAME="${VLLM_ENV_NAME:-malhtb-taubench}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8350}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"

HARNESS_NAME="${HARNESS_NAME:-harness}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"

VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_${HARNESS_NAME}_gpu${CUDA_VISIBLE_DEVICES}_port${VLLM_PORT}.pid"
VLLM_WAIT_TIMEOUT_SEC="${VLLM_WAIT_TIMEOUT_SEC:-600}"
VLLM_CURL_CONNECT_TIMEOUT="${VLLM_CURL_CONNECT_TIMEOUT:-5}"
VLLM_CURL_MAX_TIME="${VLLM_CURL_MAX_TIME:-10}"
LLM_API_KEY="${LLM_API_KEY:-EMPTY}"

# API ports for Plan B (+ legacy consecutive ports for cleanup).
HARNESS_API_PORTS=(8350 8360 8370 8351 8352)

mkdir -p "${LOG_DIR}"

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

_pids_on_port() {
  local port="$1"
  local pids=""

  if command -v ss >/dev/null 2>&1; then
    pids="$(
      ss -tlnp 2>/dev/null \
        | awk -v p=":${port}" '$4 ~ p {print}' \
        | grep -oP 'pid=\K[0-9]+' \
        | sort -u || true
    )"
  fi

  if [[ -z "${pids}" ]] && command -v netstat >/dev/null 2>&1; then
    pids="$(
      netstat -tlnp 2>/dev/null \
        | awk -v p=":${port}" '$4 ~ p {print $7}' \
        | sed 's#/.*##' \
        | grep -E '^[0-9]+$' \
        | sort -u || true
    )"
  fi

  echo "${pids}"
}

_is_vllm_related_process() {
  local cmd="$1"
  [[ "${cmd}" == *"vllm serve"* ]] \
    || [[ "${cmd}" == *"vllm.entrypoints"* ]] \
    || [[ "${cmd}" == *"multiprocessing.spawn"* ]] \
    || [[ "${cmd}" == *"multiprocessing.resource_tracker"* ]]
}

curl_vllm_health() {
  curl -sf \
    --connect-timeout "${VLLM_CURL_CONNECT_TIMEOUT}" \
    --max-time "${VLLM_CURL_MAX_TIME}" \
    "${VLLM_API_BASE}/models" >/dev/null 2>&1
}

wait_for_vllm() {
  local timeout_sec="${1:-${VLLM_WAIT_TIMEOUT_SEC}}"
  local elapsed=0
  local next_log=0
  local vllm_pid=""

  if [[ -f "${VLLM_PID_FILE}" ]]; then
    vllm_pid="$(cat "${VLLM_PID_FILE}")"
  fi

  while (( elapsed < timeout_sec )); do
    if [[ -n "${vllm_pid}" ]] && ! kill -0 "${vllm_pid}" 2>/dev/null; then
      echo "vLLM pid=${vllm_pid} exited before becoming ready (harness=${HARNESS_NAME}, port=${VLLM_PORT})" >&2
      _print_latest_vllm_log_tail
      return 1
    fi

    if curl_vllm_health; then
      echo "vLLM ready at ${VLLM_API_BASE} (harness=${HARNESS_NAME}, gpu=${CUDA_VISIBLE_DEVICES}, waited=${elapsed}s)"
      return 0
    fi

    if (( elapsed >= next_log )); then
      echo "Waiting for vLLM at ${VLLM_API_BASE} ... ${elapsed}/${timeout_sec}s"
      next_log=$((elapsed + 30))
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  echo "Timed out waiting for vLLM at ${VLLM_API_BASE} after ${timeout_sec}s" >&2
  _print_latest_vllm_log_tail
  return 1
}

_print_latest_vllm_log_tail() {
  local latest_log
  latest_log="$(ls -t "${LOG_DIR}"/vllm_${SERVED_MODEL_NAME}_${HARNESS_NAME}_*.log 2>/dev/null | head -1 || true)"
  if [[ -n "${latest_log}" && -f "${latest_log}" ]]; then
    echo "Latest vLLM log (${latest_log}):" >&2
    tail -30 "${latest_log}" >&2 || true
  fi
}

is_vllm_running() {
  curl_vllm_health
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

_kill_pid_tree() {
  local pid="$1"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  pkill -TERM -P "${pid}" 2>/dev/null || true
  kill -TERM "${pid}" 2>/dev/null || true
  sleep 1
  if kill -0 "${pid}" 2>/dev/null; then
    pkill -KILL -P "${pid}" 2>/dev/null || true
    kill -KILL "${pid}" 2>/dev/null || true
  fi
}

stop_port_listeners() {
  local port="$1"
  local pid cmd
  for pid in $(_pids_on_port "${port}"); do
    cmd="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if _is_vllm_related_process "${cmd}"; then
      echo "Stopping listener on port ${port}: pid=${pid}"
      _kill_pid_tree "${pid}"
    elif [[ -n "${cmd}" ]]; then
      echo "Skip non-vLLM listener on port ${port}: pid=${pid} cmd=${cmd}"
    fi
  done
}

stop_stale_vllm() {
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
      if is_vllm_running; then
        echo "vLLM already healthy at ${VLLM_API_BASE} (pid=${old_pid})"
        return 0
      fi
      echo "Stopping stale vLLM pid=${old_pid} for harness=${HARNESS_NAME} port=${VLLM_PORT}"
      _kill_pid_tree "${old_pid}"
    fi
    rm -f "${VLLM_PID_FILE}"
  fi

  # Free API port and common vLLM internal fallback port (API+1).
  stop_port_listeners "${VLLM_PORT}"
  stop_port_listeners "$((VLLM_PORT + 1))"
}
