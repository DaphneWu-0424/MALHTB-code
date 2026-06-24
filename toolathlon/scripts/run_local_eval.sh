#!/usr/bin/env bash
# Official Toolathlon full local evaluation (scripts/run_parallel.sh).
# Requires Docker/Podman, MCP credentials, and global_preparation setup per upstream README.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repo
activate_conda_env

if ! command -v docker >/dev/null 2>&1 && ! command -v podman >/dev/null 2>&1; then
  echo "ERROR: local Toolathlon eval requires docker or podman."
  exit 1
fi

if ! is_vllm_running; then
  bash "${SCRIPT_DIR}/start_vllm_server.sh"
fi

RUN_TAG="${RUN_TAG:-qwen3_4b_thinking_toolathlon_$(date +%Y%m%d_%H%M%S)}"
DUMP_PATH="${RESULTS_DIR}/${RUN_TAG}"
mkdir -p "${DUMP_PATH}"

export TOOLATHLON_OPENAI_API_KEY TOOLATHLON_OPENAI_BASE_URL

echo "========== Toolathlon local full eval (official run_parallel.sh) =========="
cd "${REPO_DIR}"

if [[ ! -f "${REPO_DIR}/.malhtb_env_installed" ]]; then
  echo "First-time local setup: running official install_env_minimal.sh ..."
  bash global_preparation/install_env_minimal.sh false
  bash global_preparation/pull_toolathlon_image.sh
  touch "${REPO_DIR}/.malhtb_env_installed"
fi

bash scripts/run_parallel.sh \
  "${SERVED_MODEL_NAME}" \
  "${DUMP_PATH}" \
  unified \
  "${TOOLATHLON_WORKERS}"

if [[ -f "${DUMP_PATH}/eval_stats.json" ]]; then
  cp "${DUMP_PATH}/eval_stats.json" "${DUMP_PATH}/summary.json"
fi

echo "Toolathlon local eval complete: ${DUMP_PATH}"
