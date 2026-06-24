#!/usr/bin/env bash
# Step 3 entry point: LangGraph budget-matched evidence run on AppWorld.
set -euo pipefail

MALHTB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${MALHTB_ROOT}"

CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-mafbench}"
LOG_DIR="${HARNESS_EVAL_LOG_DIR:-${MALHTB_ROOT}/logs/harness_eval}"
TS="$(date +%Y%m%d_%H%M%S)"
COORDINATOR_LOG="${LOG_DIR}/nohup_step3_${TS}.log"

mkdir -p "${LOG_DIR}"
export HARNESS_EVAL_LOG_DIR="${LOG_DIR}"
export PYTHONUNBUFFERED=1
export VLLM_WAIT_TIMEOUT_SEC="${VLLM_WAIT_TIMEOUT_SEC:-600}"
export HARNESS_EVAL_CLEAN="${HARNESS_EVAL_CLEAN:-1}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set +u
conda activate "${CONDA_ENV_NAME}"
set -u

echo "============================================================"
echo " MALHTB Step 3 — budget-matched harness eval"
echo " Config: configs/harness_eval_step3.yaml"
echo " Log:    ${COORDINATOR_LOG}"
echo "============================================================"

python3 scripts/run_harness_eval.py \
  --config configs/harness_eval_step3.yaml \
  --sequential \
  "$@"
