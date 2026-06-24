#!/usr/bin/env bash
# Stop ClawEval vLLM server if started by MALHTB harness.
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
