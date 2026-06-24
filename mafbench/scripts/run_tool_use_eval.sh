#!/usr/bin/env bash
# Tool-use benchmark — StableToolBench via run_all.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

echo "========== MAFBench: Tool Use (StableToolBench) =========="
bash "${SCRIPT_DIR}/start_toolbench_server.sh"

run_in_repo single_agent/tool_use/run_all.py
