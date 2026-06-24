#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

echo "========== MAFBench: Specialization =========="
run_in_repo "${MAFBENCH_ROOT}/scripts/run_specialization_eval.py"
