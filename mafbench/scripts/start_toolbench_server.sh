#!/usr/bin/env bash
# Start StableToolBench virtual API server (required for tool_use benchmark).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
activate_conda_env
require_repo

if is_toolbench_running; then
  echo "StableToolBench server already running on port ${TOOLBENCH_PORT}"
  exit 0
fi

cd "${REPO_DIR}"
python "${MAFBENCH_ROOT}/scripts/apply_model_config.py"

LOG_FILE="${LOG_DIR}/toolbench_server_$(date +%Y%m%d_%H%M%S).log"
echo "Starting StableToolBench server on port ${TOOLBENCH_PORT} ..."

nohup python single_agent/tool_use/StableToolBench/server/main.py \
  >"${LOG_FILE}" 2>&1 &

echo $! >"${TOOLBENCH_PID_FILE}"
echo "StableToolBench pid=$(cat "${TOOLBENCH_PID_FILE}") log=${LOG_FILE}"
wait_for_toolbench_server 120
