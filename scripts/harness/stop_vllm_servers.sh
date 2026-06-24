#!/usr/bin/env bash
# Stop harness-eval vLLM servers.
#
# Usage:
#   bash scripts/harness/stop_vllm_servers.sh            # vLLM only (safe for preflight)
#   bash scripts/harness/stop_vllm_servers.sh --all      # also stop workers
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MODE="${1:---vllm-only}"

echo "============================================================"
echo " MALHTB harness eval cleanup (mode=${MODE})"
echo " LogDir: ${LOG_DIR}"
echo " Ports:  ${HARNESS_API_PORTS[*]}"
echo "============================================================"

if [[ "${MODE}" == "--all" ]]; then
  for pattern in "run_harness_eval.py --sequential"; do
    pids="$(pgrep -f "${pattern}" 2>/dev/null || true)"
    for pid in ${pids:-}; do
      echo "Stopping ${pattern} pid=${pid}"
      _kill_pid_tree "${pid}"
    done
  done
fi

shopt -s nullglob
for pid_file in "${LOG_DIR}"/vllm_*_port*.pid; do
  if [[ -f "${pid_file}" ]]; then
    echo "Stopping $(basename "${pid_file}") pid=$(cat "${pid_file}")"
    _kill_pid_tree "$(cat "${pid_file}")"
    rm -f "${pid_file}"
  fi
done
shopt -u nullglob

for port in "${HARNESS_API_PORTS[@]}"; do
  stop_port_listeners "${port}"
done

# Also stop top-level vllm serve processes on harness API ports.
for port in 8350 8360 8370; do
  pids="$(pgrep -f "vllm serve .* --port ${port}" 2>/dev/null || true)"
  for pid in ${pids:-}; do
    echo "Stopping vllm serve on port ${port}: pid=${pid}"
    _kill_pid_tree "${pid}"
  done
done

echo "Cleanup complete."
