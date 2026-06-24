#!/usr/bin/env bash
# Run one MultiAgentBench scenario (all 100 tasks) via official MARBLE engine.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

SCENARIO="${1:-}"
if [[ -z "${SCENARIO}" ]]; then
  echo "Usage: $0 <scenario>"
  echo "Scenarios: research coding bargaining database minecraft"
  exit 1
fi

require_conda_env
activate_conda_env
require_marble_repo

if [[ "${SCENARIO}" == "minecraft" && "${SKIP_MINECRAFT_IF_UNAVAILABLE}" == "1" ]]; then
  if ! minecraft_server_available; then
    echo "SKIP minecraft: no server at ${MINECRAFT_HOST}:${MINECRAFT_PORT}"
    echo "Set MINECRAFT_HOST/MINECRAFT_PORT or SKIP_MINECRAFT_IF_UNAVAILABLE=0 to force run."
    exit 0
  fi
fi

CONFIG_SCENARIO_DIR="${GENERATED_CONFIG_DIR}/${SCENARIO}"
if [[ ! -d "${CONFIG_SCENARIO_DIR}" ]]; then
  echo "Missing configs for ${SCENARIO}. Run scripts/generate_all_configs.sh first."
  exit 1
fi

MODEL_SLUG="$(safe_model_slug)"
SCENARIO_LOG="${LOG_DIR}/nohup_${SCENARIO}_${MODEL_SLUG}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${RESULTS_DIR}/${SCENARIO}/${MODEL_SLUG}"

mapfile -t TASK_CONFIGS < <(find "${CONFIG_SCENARIO_DIR}" -maxdepth 1 -name 'task_*.yaml' | sort -V)
if [[ ${#TASK_CONFIGS[@]} -eq 0 ]]; then
  echo "No task configs found in ${CONFIG_SCENARIO_DIR}"
  exit 1
fi

echo "========== MultiAgentBench scenario=${SCENARIO} tasks=${#TASK_CONFIGS[@]} =========="
echo "Log: ${SCENARIO_LOG}"

(
  cd "${MARBLE_REPO}"
  export OPENAI_API_KEY="${LLM_API_KEY}"
  export OPENAI_API_BASE="${VLLM_API_BASE}"
  export PYTHONPATH="${MARBLE_REPO}:${PYTHONPATH:-}"

  for cfg in "${TASK_CONFIGS[@]}"; do
    task_name="$(basename "${cfg}")"
    echo "[$(date '+%F %T')] START ${SCENARIO} ${task_name}"
    if python marble/main.py --config_path "${cfg}"; then
      echo "[$(date '+%F %T')] DONE  ${SCENARIO} ${task_name}"
    else
      echo "[$(date '+%F %T')] FAIL  ${SCENARIO} ${task_name}" >&2
    fi
  done
) 2>&1 | tee "${SCENARIO_LOG}"

echo "========== ${SCENARIO} complete. Results: ${RESULTS_DIR}/${SCENARIO}/${MODEL_SLUG} =========="
