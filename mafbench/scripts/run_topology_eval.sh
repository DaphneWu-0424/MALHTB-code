#!/usr/bin/env bash
# Multi-agent coordination / topology — run_all_experiments
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

echo "========== MAFBench: Coordination / Topology =========="
run_in_repo -m multi_agent.topology.run_all_experiments
