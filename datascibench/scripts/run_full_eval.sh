#!/usr/bin/env bash
# Full official DataSciBench pipeline: generation + evaluate.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repo
activate_conda_env

if ! is_vllm_running; then
  bash "${SCRIPT_DIR}/start_vllm_server.sh"
fi

bash "${SCRIPT_DIR}/download_ground_truth.sh"
bash "${SCRIPT_DIR}/run_generation.sh"
bash "${SCRIPT_DIR}/run_official_eval.sh"
