#!/usr/bin/env bash
# τ¹-bench: original airline + retail (tool-calling agent, legacy task set).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repos
activate_conda_env

if ! is_vllm_running; then
  "${SCRIPT_DIR}/start_vllm_server.sh"
fi

export OPENAI_API_KEY="${LLM_API_KEY}"
export OPENAI_API_BASE="${VLLM_API_BASE}"

RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_tau1_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${RESULTS_DIR}/tau1/${RUN_TAG}"
mkdir -p "${OUT_DIR}"

for env in retail airline; do
  echo "========== τ¹ run env=${env} =========="
  python "${TAU1_REPO}/run.py" \
    --agent-strategy tool-calling \
    --env "${env}" \
    --model "${SERVED_MODEL_NAME}" \
    --model-provider openai \
    --user-model "${SERVED_MODEL_NAME}" \
    --user-model-provider openai \
    --user-strategy llm \
    --temperature 0.0 \
    --num-trials "${NUM_TRIALS}" \
    --max-concurrency "${MAX_CONCURRENCY}" \
    | tee "${OUT_DIR}/${env}.log"
done

echo "τ¹ results logs: ${OUT_DIR}"
