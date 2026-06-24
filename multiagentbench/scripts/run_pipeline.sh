#!/usr/bin/env bash
# MultiAgentBench full pipeline: env → patch → docker → vLLM → configs → official eval.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

MALHTB_ROOT="$(cd "${MAB_ROOT}/.." && pwd)"
RUN_MODE="${RUN_MODE:-official}"  # official | harness

echo "============================================================"
echo " MultiAgentBench pipeline"
echo " Mode:     ${RUN_MODE}"
echo " Model:    ${MODEL_PATH}"
echo " GPU:      ${CUDA_VISIBLE_DEVICES}"
echo " vLLM:     ${VLLM_API_BASE}"
echo " Scenarios:${SCENARIOS}"
echo "============================================================"

require_conda_env
if [[ ! -d "${CONDA_BASE}/envs/${VLLM_CONDA_ENV}" ]]; then
  echo "Missing vLLM conda env '${VLLM_CONDA_ENV}'. Create malhtb-taubench first."
  exit 1
fi

if [[ ! -d "${MARBLE_REPO}/marble" ]]; then
  echo "MARBLE repo missing — running setup ..."
  bash "${MAB_ROOT}/scripts/setup_repos.sh"
  bash "${MAB_ROOT}/setup/create_conda_env.sh"
fi

echo "[$(date -Iseconds)] >>> patch_marble_local.sh"
bash "${MAB_ROOT}/scripts/patch_marble_local.sh"

echo "[$(date -Iseconds)] >>> prepare_docker_images.sh"
bash "${SCRIPT_DIR}/prepare_docker_images.sh"

echo "[$(date -Iseconds)] >>> start_vllm_server.sh"
bash "${SCRIPT_DIR}/start_vllm_server.sh"

echo "[$(date -Iseconds)] >>> generate_all_configs.sh"
bash "${SCRIPT_DIR}/generate_all_configs.sh"

if [[ "${RUN_MODE}" == "harness" ]]; then
  HARNESS_ENV="${HARNESS_CONDA_ENV:-malhtb-mafbench}"
  HARNESS_CONFIG="${HARNESS_EVAL_CONFIG:-${MALHTB_ROOT}/configs/harness_eval_multiagentbench.yaml}"
  if [[ ! -d "${CONDA_BASE}/envs/${HARNESS_ENV}" ]]; then
    echo "Missing harness conda env '${HARNESS_ENV}'."
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  set +u
  conda activate "${HARNESS_ENV}"
  set -u
  export PYTHONUNBUFFERED=1
  export HARNESS_EVAL_LOG_DIR="${MALHTB_ROOT}/logs/harness_eval"
  mkdir -p "${HARNESS_EVAL_LOG_DIR}"
  echo "[$(date -Iseconds)] >>> MALHTB harness eval (multiagentbench)"
  cd "${MALHTB_ROOT}"
  python3 scripts/run_harness_eval.py \
    --config "${HARNESS_CONFIG}" \
    --sequential \
    --skip-vllm \
    --api-base "${VLLM_API_BASE}" \
    "$@"
else
  echo "[$(date -Iseconds)] >>> official MARBLE scenario eval"
  for scenario in ${SCENARIOS}; do
    if [[ "${scenario}" == "minecraft" ]] && [[ "${SKIP_MINECRAFT_IF_UNAVAILABLE:-1}" == "1" ]]; then
      if ! minecraft_server_available; then
        echo "Skipping minecraft (server ${MINECRAFT_HOST}:${MINECRAFT_PORT} unavailable)."
        continue
      fi
    fi
    bash "${SCRIPT_DIR}/run_scenario_eval.sh" "${scenario}"
  done

  MODEL_SLUG="$(safe_model_slug)"
  SUMMARY_FILE="${RESULTS_DIR}/summary_${MODEL_SLUG}.txt"
  {
    echo "MultiAgentBench full evaluation summary"
    echo "Model: ${AGENT_LLM}"
    echo "GPU: ${CUDA_VISIBLE_DEVICES}"
    echo "vLLM: ${VLLM_API_BASE}"
    echo "Date: $(date -Iseconds)"
    echo "----------------------------------------"
    for scenario in ${SCENARIOS}; do
      result_dir="${RESULTS_DIR}/${scenario}/${MODEL_SLUG}"
      if [[ -d "${result_dir}" ]]; then
        count=$(find "${result_dir}" -type f | wc -l)
        echo "${scenario}: ${count} result files in ${result_dir}"
      else
        echo "${scenario}: (no results)"
      fi
    done
  } | tee "${SUMMARY_FILE}"
  echo "Summary: ${SUMMARY_FILE}"
fi

echo "============================================================"
echo " MultiAgentBench pipeline finished."
echo "============================================================"
