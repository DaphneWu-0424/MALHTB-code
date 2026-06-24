#!/usr/bin/env bash
# Official Toolathlon evaluation via public eval service (EVAL_SERVICE_README.md private mode).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repo
activate_conda_env

if ! is_vllm_running; then
  try_reuse_shared_vllm || bash "${SCRIPT_DIR}/start_vllm_server.sh"
fi

RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_toolathlon_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${RESULTS_DIR}/${RUN_TAG}"
mkdir -p "${OUTPUT_DIR}"

echo "========== Toolathlon public eval service (official private mode) =========="
echo "Server: ${TOOLATHLON_SERVER_HOST}:${TOOLATHLON_SERVER_PORT}"
echo "Model:  ${SERVED_MODEL_NAME} @ ${TOOLATHLON_OPENAI_BASE_URL}"

cd "${REPO_DIR}"
python eval_client.py run \
  --mode private \
  --base-url "${TOOLATHLON_OPENAI_BASE_URL}" \
  --model-name "${SERVED_MODEL_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --server-host "${TOOLATHLON_SERVER_HOST}" \
  --api-key "${TOOLATHLON_OPENAI_API_KEY}" \
  --workers "${TOOLATHLON_WORKERS}" \
  --server-port "${TOOLATHLON_SERVER_PORT}" \
  --ws-proxy-port "${TOOLATHLON_WS_PROXY_PORT}"

if [[ -f "${OUTPUT_DIR}/eval_stats.json" ]]; then
  cp "${OUTPUT_DIR}/eval_stats.json" "${OUTPUT_DIR}/summary.json"
fi

echo "Toolathlon public eval complete: ${OUTPUT_DIR}"
