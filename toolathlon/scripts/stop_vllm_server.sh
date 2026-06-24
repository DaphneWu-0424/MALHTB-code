#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

_kill_pid_tree() {
  local pid="$1"
  if ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  echo "Stopping vLLM pid=${pid}"
  pkill -TERM -P "${pid}" 2>/dev/null || true
  kill "${pid}" 2>/dev/null || true
  sleep 2
  if kill -0 "${pid}" 2>/dev/null; then
    pkill -KILL -P "${pid}" 2>/dev/null || true
    kill -9 "${pid}" 2>/dev/null || true
  fi
}

if [[ -f "${VLLM_PID_FILE}" ]]; then
  pid="$(cat "${VLLM_PID_FILE}")"
  _kill_pid_tree "${pid}"
  rm -f "${VLLM_PID_FILE}"
fi

if command -v fuser >/dev/null 2>&1; then
  for port in "${VLLM_PORT}" 8336 8337; do
    port_pids="$(fuser "${port}/tcp" 2>/dev/null || true)"
    for pid in ${port_pids}; do
      if [[ -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]]; then
        _kill_pid_tree "${pid}"
      fi
    done
  done
fi

echo "vLLM stopped (port ${VLLM_PORT})."
