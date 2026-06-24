#!/usr/bin/env bash
# Shared configuration for MALHTB τ-bench evaluation harness.

set -euo pipefail

TAUBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
REPOS_DIR="${TAUBENCH_ROOT}/repos"
TAU1_REPO="${REPOS_DIR}/tau-bench"
TAU2_REPO="${REPOS_DIR}/tau2-bench"
LOG_DIR="${TAUBENCH_ROOT}/logs"
RESULTS_DIR="${TAUBENCH_ROOT}/results"
CONFIG_DIR="${TAUBENCH_ROOT}/configs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-taubench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# Agent model (local vLLM)
MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8200}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"

# τ²/τ³ (tau2 CLI) defaults — aligned with leaderboard text submission
NUM_TRIALS="${NUM_TRIALS:-4}"
TASK_SPLIT="${TASK_SPLIT:-base}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-2}"
MAX_STEPS="${MAX_STEPS:-200}"
SEED="${SEED:-300}"
AUTO_RESUME="${AUTO_RESUME:-1}"

# LLM routing via LiteLLM + OpenAI-compatible vLLM endpoint
LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-${LLM_API_KEY}}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-${VLLM_API_BASE}}"
export LITELLM_LOG="${LITELLM_LOG:-ERROR}"

AGENT_LLM="${AGENT_LLM:-openai/${SERVED_MODEL_NAME}}"
USER_LLM="${USER_LLM:-openai/${SERVED_MODEL_NAME}}"
# num_retries=0 avoids litellm internal retries that drop api_key
AGENT_LLM_ARGS="${AGENT_LLM_ARGS:-{\"api_key\":\"${LLM_API_KEY}\",\"api_base\":\"${VLLM_API_BASE}\",\"base_url\":\"${VLLM_API_BASE}\",\"temperature\":0.0,\"num_retries\":0}}"
USER_LLM_ARGS="${USER_LLM_ARGS:-{\"api_key\":\"${LLM_API_KEY}\",\"api_base\":\"${VLLM_API_BASE}\",\"base_url\":\"${VLLM_API_BASE}\",\"temperature\":0.0,\"num_retries\":0}}"
export MALHTB_EVAL_LLM="${MALHTB_EVAL_LLM:-${AGENT_LLM}}"
export MALHTB_EVAL_LLM_ARGS="${MALHTB_EVAL_LLM_ARGS:-${AGENT_LLM_ARGS}}"
export AGENT_LLM_ARGS USER_LLM_ARGS

# τ³ banking_knowledge offline retrieval (no embedding API required)
BANKING_RETRIEVAL_CONFIG="${BANKING_RETRIEVAL_CONFIG:-bm25}"

# vLLM serve options for Qwen3-Thinking tool calling
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.78}"

export TAU2_DATA_DIR="${TAU2_DATA_DIR:-${TAU2_REPO}/data}"

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

activate_conda_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  # conda activate/deactivate hooks reference unset CONDA_BACKUP_* vars; incompatible with set -u
  set +u
  conda activate "${CONDA_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

require_conda_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${TAUBENCH_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_repos() {
  if [[ ! -d "${TAU2_REPO}/src/tau2" ]]; then
    echo "Missing tau2-bench at ${TAU2_REPO}. Run: ${TAUBENCH_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
}

wait_for_vllm() {
  local retries="${1:-120}"
  local i=0
  while (( i < retries )); do
    if curl -sf "${VLLM_API_BASE}/models" >/dev/null 2>&1; then
      echo "vLLM ready at ${VLLM_API_BASE}"
      return 0
    fi
    sleep 5
    i=$((i + 1))
  done
  echo "Timed out waiting for vLLM at ${VLLM_API_BASE}"
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local vpid
    vpid="$(cat "${VLLM_PID_FILE}")"
    if ! kill -0 "${vpid}" 2>/dev/null; then
      echo "vLLM process ${vpid} is not running. Recent log output:"
      local latest_log
      latest_log="$(ls -t "${LOG_DIR}"/vllm_${SERVED_MODEL_NAME}_*.log 2>/dev/null | head -1)"
      if [[ -n "${latest_log}" && -f "${latest_log}" ]]; then
        tail -30 "${latest_log}"
      fi
    fi
  fi
  return 1
}

is_vllm_running() {
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  fi
  curl -sf "${VLLM_API_BASE}/models" >/dev/null 2>&1
}

tau2_run_domain() {
  local domain="$1"
  local save_to="$2"
  local extra_args=()
  if [[ "${domain}" == "banking_knowledge" ]]; then
    extra_args+=(--retrieval-config "${BANKING_RETRIEVAL_CONFIG}")
  fi
  if [[ "${AUTO_RESUME}" == "1" ]]; then
    extra_args+=(--auto-resume)
  fi

  echo "========== tau2 run: domain=${domain} save_to=${save_to} =========="
  python "${TAUBENCH_ROOT}/scripts/tau2_with_local_config.py" run \
    --domain "${domain}" \
    --agent-llm "${AGENT_LLM}" \
    --user-llm "${USER_LLM}" \
    --agent-llm-args "${AGENT_LLM_ARGS}" \
    --user-llm-args "${USER_LLM_ARGS}" \
    --num-trials "${NUM_TRIALS}" \
    --task-split-name "${TASK_SPLIT}" \
    --max-concurrency "${MAX_CONCURRENCY}" \
    --max-steps "${MAX_STEPS}" \
    --seed "${SEED}" \
    --save-to "${save_to}" \
    --log-level INFO \
    "${extra_args[@]}"
}
