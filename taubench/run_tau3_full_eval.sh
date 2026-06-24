#!/usr/bin/env bash
# One-click full τ³-bench text evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_tau3_full_eval.sh
#   CUDA_VISIBLE_DEVICES=2 ./run_tau3_full_eval.sh
#
# Optional env overrides: see configs/qwen3_4b_thinking.env and scripts/lib/common.sh
set -euo pipefail

TAUBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${TAUBENCH_ROOT}/configs/qwen3_4b_thinking.env"
_PRESERVE_CUDA="${CUDA_VISIBLE_DEVICES:-}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
fi

if [[ -n "${_PRESERVE_CUDA}" ]]; then
  export CUDA_VISIBLE_DEVICES="${_PRESERVE_CUDA}"
fi

echo "============================================================"
echo " MALHTB τ³-bench full evaluation"
echo " Model: ${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES:-0}"
echo " Trials per domain: ${NUM_TRIALS:-4}"
echo "============================================================"

# Ensure repos + conda env exist
if [[ ! -d "${CONDA_BASE:-/home/test/test12/miniforge3}/envs/${CONDA_ENV_NAME:-malhtb-taubench}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${TAUBENCH_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -d "${TAUBENCH_ROOT}/repos/tau2-bench/src/tau2" ]]; then
  bash "${TAUBENCH_ROOT}/scripts/setup_repos.sh"
fi

# Run τ³ domains (retail, airline, telecom, banking_knowledge)
bash "${TAUBENCH_ROOT}/scripts/run_tau3_eval.sh"

echo "============================================================"
echo " τ³-bench evaluation complete."
echo " Results under: ${TAUBENCH_ROOT}/results/tau3/"
echo "============================================================"
