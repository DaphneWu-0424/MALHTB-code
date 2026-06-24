#!/usr/bin/env bash
# Stop DataSciBench vLLM server if started by MALHTB harness.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

if [[ -f "${VLLM_PID_FILE}" ]]; then
  pid="$(cat "${VLLM_PID_FILE}")"
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" || true
    sleep 2
    kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${VLLM_PID_FILE}"
fi

# Legacy single-GPU pid file (pre gpu slug)
legacy_pid="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"
if [[ -f "${legacy_pid}" ]]; then
  pid="$(cat "${legacy_pid}")"
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    sleep 1
    kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${legacy_pid}"
fi

if command -v fuser >/dev/null 2>&1; then
  fuser -k "${VLLM_PORT}/tcp" 2>/dev/null || true
fi

echo "vLLM stopped (port ${VLLM_PORT})."
