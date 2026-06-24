#!/usr/bin/env bash
# Generate YAML task configs from official multiagentbench jsonl datasets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
activate_conda_env
require_marble_repo

MODEL_SLUG="$(safe_model_slug)"

python "${SCRIPT_DIR}/generate_configs.py" \
  --marble-root "${MARBLE_REPO}" \
  --output-root "${GENERATED_CONFIG_DIR}" \
  --result-root "${RESULTS_DIR}" \
  --agent-llm "${AGENT_LLM}" \
  --eval-llm "${EVAL_LLM}" \
  --model-slug "${MODEL_SLUG}" \
  --scenarios ${SCENARIOS} \
  --research-coordinate-mode "${RESEARCH_COORDINATE_MODE}" \
  --research-max-iterations "${RESEARCH_MAX_ITERATIONS}" \
  --coding-coordinate-mode "${CODING_COORDINATE_MODE}" \
  --coding-max-iterations "${CODING_MAX_ITERATIONS}" \
  --bargaining-coordinate-mode "${BARGAINING_COORDINATE_MODE}" \
  --bargaining-max-iterations "${BARGAINING_MAX_ITERATIONS}" \
  --database-coordinate-mode "${DATABASE_COORDINATE_MODE}" \
  --database-max-iterations "${DATABASE_MAX_ITERATIONS}" \
  --minecraft-coordinate-mode "${MINECRAFT_COORDINATE_MODE}" \
  --minecraft-max-iterations "${MINECRAFT_MAX_ITERATIONS}" \
  --minecraft-host "${MINECRAFT_HOST}" \
  --minecraft-port "${MINECRAFT_PORT}"

echo "Configs written under ${GENERATED_CONFIG_DIR}"
