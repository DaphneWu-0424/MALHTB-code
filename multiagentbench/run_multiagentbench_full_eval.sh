#!/usr/bin/env bash
# One-click full MultiAgentBench evaluation for Qwen3-4B-Thinking-2507 (local vLLM).
#
# Usage:
#   ./run_multiagentbench_full_eval.sh
#   CUDA_VISIBLE_DEVICES=2 ./run_multiagentbench_full_eval.sh
#
# Optional env overrides: see configs/qwen3_4b_thinking.env and scripts/lib/common.sh
set -euo pipefail

MAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MAB_ROOT}/configs/qwen3_4b_thinking.env"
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
echo " MALHTB MultiAgentBench full evaluation"
echo " Model: ${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES:-0}"
echo " Scenarios: ${SCENARIOS:-research coding bargaining database minecraft}"
echo "============================================================"

if [[ ! -d "${CONDA_BASE:-/home/test/test12/miniforge3}/envs/${CONDA_ENV_NAME:-malhtb-multiagentbench}" ]]; then
  echo "Creating conda environment (first run only) ..."
  bash "${MAB_ROOT}/setup/create_conda_env.sh"
fi

if [[ ! -d "${MAB_ROOT}/repos/MARBLE/marble" ]]; then
  bash "${MAB_ROOT}/scripts/setup_repos.sh"
  bash "${MAB_ROOT}/setup/create_conda_env.sh"
fi

bash "${MAB_ROOT}/scripts/run_pipeline.sh"
