#!/usr/bin/env bash
# Shared configuration for MALHTB ClawEval official evaluation harness.

set -euo pipefail

CLAWEVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
REPO_DIR="${CLAWEVAL_ROOT}/repos/claw-eval"
LOG_DIR="${CLAWEVAL_ROOT}/logs"
RESULTS_DIR="${CLAWEVAL_ROOT}/results"
CONFIG_DIR="${CLAWEVAL_ROOT}/configs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-claweval}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8330}"
VLLM_API_BASE="${VLLM_API_BASE:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}.pid"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
OPENAI_API_BASE="${OPENAI_API_BASE:-${VLLM_API_BASE}}"

JUDGE_API_KEY="${JUDGE_API_KEY:-${OPENROUTER_API_KEY:-}}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://openrouter.ai/api/v1}"
JUDGE_MODEL_ID="${JUDGE_MODEL_ID:-google/gemini-3-flash-preview}"
USER_AGENT_API_KEY="${USER_AGENT_API_KEY:-${OPENROUTER_API_KEY:-}}"

CLAWEVAL_TRIALS="${CLAWEVAL_TRIALS:-3}"
CLAWEVAL_PARALLEL="${CLAWEVAL_PARALLEL:-4}"
CLAWEVAL_USE_SANDBOX="${CLAWEVAL_USE_SANDBOX:-1}"

export OPENAI_API_KEY OPENAI_API_BASE
export JUDGE_API_KEY JUDGE_BASE_URL JUDGE_MODEL_ID USER_AGENT_API_KEY
export VLLM_HOST VLLM_PORT VLLM_API_BASE CUDA_VISIBLE_DEVICES

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

activate_conda_env() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  set +u
  conda activate "${CONDA_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

require_conda_env() {
  if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
    echo "Conda env '${CONDA_ENV_NAME}' not found. Run: ${CLAWEVAL_ROOT}/setup/create_conda_env.sh"
    exit 1
  fi
}

require_repo() {
  if [[ ! -d "${REPO_DIR}/src/claw_eval" ]]; then
    echo "Missing ClawEval repo at ${REPO_DIR}. Run: ${CLAWEVAL_ROOT}/scripts/setup_repos.sh"
    exit 1
  fi
}

require_judge_key() {
  if [[ -z "${JUDGE_API_KEY}" ]]; then
    echo "ERROR: JUDGE_API_KEY (or OPENROUTER_API_KEY) is required for official ClawEval grading."
    echo "Copy ${CONFIG_DIR}/claweval.env.example to ${CONFIG_DIR}/claweval.env and fill in keys."
    exit 1
  fi
}

vllm_http_probe() {
  local url="$1"
  python3 - <<'PY' "${url}"
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as resp:
        sys.exit(0 if 200 <= resp.status < 300 else 1)
except Exception:
    sys.exit(1)
PY
}

wait_for_vllm() {
  local retries="${1:-180}"
  local interval="${2:-5}"
  local i=0
  local health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"
  local models_url="${VLLM_API_BASE}/models"

  echo "Waiting for vLLM at ${VLLM_API_BASE} (up to $((retries * interval))s) ..."
  while (( i < retries )); do
    if vllm_http_probe "${health_url}" || vllm_http_probe "${models_url}"; then
      echo "vLLM ready at ${VLLM_API_BASE}"
      return 0
    fi
    sleep "${interval}"
    i=$((i + 1))
  done
  echo "Timed out waiting for vLLM at ${VLLM_API_BASE}"
  return 1
}

is_vllm_running() {
  local health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"
  local models_url="${VLLM_API_BASE}/models"
  if vllm_http_probe "${health_url}" || vllm_http_probe "${models_url}"; then
    return 0
  fi
  if [[ -f "${VLLM_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    rm -f "${VLLM_PID_FILE}"
  fi
  return 1
}

render_claweval_config() {
  local template="$1"
  local output="$2"
  python3 - <<'PY' "${template}" "${output}"
import os
import sys
from pathlib import Path

template = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2])

def expand(value: str) -> str:
    return os.path.expandvars(value)

lines = []
for line in template.splitlines():
    if "${" in line:
        lines.append(expand(line))
    else:
        lines.append(line)

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Rendered config: {out}")
PY
}

run_in_repo() {
  require_conda_env
  activate_conda_env
  require_repo
  cd "${REPO_DIR}"
  "$@"
}
