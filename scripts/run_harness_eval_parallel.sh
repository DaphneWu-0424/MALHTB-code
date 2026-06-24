#!/usr/bin/env bash
# Plan B entry point: three harness workers on GPU0/1/2 with dedicated vLLM ports.
#
# Foreground:
#   bash scripts/run_harness_eval_parallel.sh
#
# Background (recommended):
#   cd /home/test/test12/songzijun/MALHTB
#   TS=$(date +%Y%m%d_%H%M%S)
#   mkdir -p logs/harness_eval
#   nohup bash scripts/run_harness_eval_parallel.sh \
#     > logs/harness_eval/nohup_coordinator_${TS}.log 2>&1 &
#   echo $! > logs/harness_eval/nohup_coordinator_${TS}.pid
#
# Manual cleanup before rerun:
#   bash scripts/harness/stop_vllm_servers.sh --all
#
# Logs:
#   logs/harness_eval/nohup_coordinator_<TS>.log  — coordinator overview (poll every 30s)
#   logs/harness_eval/worker_<harness>_gpu<N>_<TS>.log — per-harness worker detail
#   logs/harness_eval/vllm_*_<harness>_*.log — per-harness vLLM server
set -euo pipefail

MALHTB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${MALHTB_ROOT}"

CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-mafbench}"
LOG_DIR="${HARNESS_EVAL_LOG_DIR:-${MALHTB_ROOT}/logs/harness_eval}"
TS="$(date +%Y%m%d_%H%M%S)"
COORDINATOR_LOG="${LOG_DIR}/nohup_coordinator_${TS}.log"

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
echo " MALHTB harness eval (Plan B parallel)"
echo " Conda:  ${CONDA_ENV_NAME}"
echo " Root:   ${MALHTB_ROOT}"
echo " LogDir: ${LOG_DIR}"
if [[ -t 1 ]]; then
  echo " Mode:   foreground (stdout/stderr -> terminal)"
else
  echo " Mode:   background (stdout/stderr -> redirect target)"
fi
echo " Worker logs: ${LOG_DIR}/worker_<harness>_gpu<N>_<TS>.log"
echo " vLLM logs:   ${LOG_DIR}/vllm_*_<harness>_*.log"
echo "============================================================"

python3 scripts/run_harness_eval.py "$@"
