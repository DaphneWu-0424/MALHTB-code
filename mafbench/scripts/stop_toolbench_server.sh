#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

if [[ -f "${TOOLBENCH_PID_FILE}" ]]; then
  pid="$(cat "${TOOLBENCH_PID_FILE}")"
  if kill -0 "${pid}" 2>/dev/null; then
    echo "Stopping StableToolBench server pid=${pid}"
    kill "${pid}" || true
  fi
  rm -f "${TOOLBENCH_PID_FILE}"
fi

echo "StableToolBench server stopped."
