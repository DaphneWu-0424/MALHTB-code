#!/usr/bin/env bash
# Run official ClawEval batch evaluation for one split (general | multimodal | multi_turn).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

SPLIT="${1:?Usage: run_split_eval.sh <general|multimodal|multi_turn>}"
RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_claweval_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RESULTS_DIR}/${RUN_TAG}"
mkdir -p "${RUN_ROOT}"

case "${SPLIT}" in
  general)
    TEMPLATE="${CONFIG_DIR}/model_qwen3_4b_thinking_general.yaml"
    ;;
  multimodal)
    TEMPLATE="${CONFIG_DIR}/model_qwen3_4b_thinking_multimodal.yaml"
    ;;
  multi_turn)
    TEMPLATE="${CONFIG_DIR}/model_qwen3_4b_thinking_user_agent.yaml"
    ;;
  *)
    echo "Unknown split: ${SPLIT}"
    exit 1
    ;;
esac

CONFIG_RENDERED="${RUN_ROOT}/config_${SPLIT}.yaml"
render_claweval_config "${TEMPLATE}" "${CONFIG_RENDERED}"

SANDBOX_ARGS=()
if [[ "${CLAWEVAL_USE_SANDBOX}" == "1" ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: CLAWEVAL_USE_SANDBOX=1 but docker is not available."
    exit 1
  fi
  SANDBOX_ARGS+=(--sandbox)
fi

TRACE_DIR="${RUN_ROOT}/${SPLIT}"
mkdir -p "${TRACE_DIR}"

echo "========== claw-eval batch: split=${SPLIT} trials=${CLAWEVAL_TRIALS} =========="
run_in_repo claw-eval batch \
  --config "${CONFIG_RENDERED}" \
  --tag "${SPLIT}" \
  --trials "${CLAWEVAL_TRIALS}" \
  --parallel "${CLAWEVAL_PARALLEL}" \
  --trace-dir "${TRACE_DIR}" \
  "${SANDBOX_ARGS[@]}"

if [[ -f "${TRACE_DIR}/batch_summary.json" ]]; then
  cp "${TRACE_DIR}/batch_summary.json" "${RUN_ROOT}/summary_${SPLIT}.json"
fi

echo "Split ${SPLIT} complete. Traces: ${TRACE_DIR}"
