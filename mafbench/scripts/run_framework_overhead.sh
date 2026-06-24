#!/usr/bin/env bash
# Framework overhead (orchestration) — aligned with run_overhead.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

echo "========== MAFBench: Framework Overhead =========="
run_in_repo -m single_agent.framework_overhead.run_overhead
