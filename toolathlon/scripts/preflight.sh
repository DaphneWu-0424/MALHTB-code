#!/usr/bin/env bash
# Quick sanity checks before launching Toolathlon evaluation.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

trap 'set +u' EXIT

echo "========== Toolathlon preflight =========="
errors=0

require_conda_env
activate_conda_env

python - <<'PY' || errors=$((errors + 1))
import vllm, torch, openai, typer, httpx
print(f"OK  Python deps: vllm={vllm.__version__}, torch={torch.__version__}")
PY

if [[ -f "${REPO_DIR}/eval_client.py" ]]; then
  echo "OK  Toolathlon repo: ${REPO_DIR}"
else
  echo "FAIL Toolathlon repo missing. Run: ${TOOLATHLON_ROOT}/scripts/setup_repos.sh"
  errors=$((errors + 1))
fi

if [[ -d "${MODEL_PATH}" ]]; then
  echo "OK  Model path: ${MODEL_PATH}"
else
  echo "FAIL Model not found: ${MODEL_PATH}"
  errors=$((errors + 1))
fi

if try_reuse_shared_vllm; then
  echo "OK  vLLM reuse: ${VLLM_API_BASE}"
elif is_vllm_running; then
  echo "OK  vLLM running: ${VLLM_API_BASE}"
else
  free_mib="$(gpu_free_mib 2>/dev/null || true)"
  free_mib="${free_mib:-0}"
  if [[ "${free_mib}" =~ ^[0-9]+$ ]] && [[ "${free_mib}" -ge 16000 ]]; then
    echo "OK  GPU ${CUDA_VISIBLE_DEVICES} free memory: ${free_mib} MiB (enough to start vLLM)"
  else
    echo "WARN GPU ${CUDA_VISIBLE_DEVICES} free memory: ${free_mib} MiB (need ~16+ GiB for vLLM)"
    echo "     Stop other GPU jobs, pick a free GPU, or reuse MAFBench vLLM on port 8320."
  fi
fi

if curl -sf --connect-timeout 10 "http://${TOOLATHLON_SERVER_HOST}:${TOOLATHLON_SERVER_PORT}/" >/dev/null 2>&1; then
  echo "OK  Eval server reachable: ${TOOLATHLON_SERVER_HOST}:${TOOLATHLON_SERVER_PORT}"
  cd "${REPO_DIR}"
  check_out="$(python eval_client.py check --server-host "${TOOLATHLON_SERVER_HOST}" --server-port "${TOOLATHLON_SERVER_PORT}" 2>&1 || true)"
  if echo "${check_out}" | grep -qiE 'idle|available|ready'; then
    echo "OK  Eval server idle"
  elif echo "${check_out}" | grep -qi 'busy'; then
    echo "WARN Eval server is busy (another job running). Wait or retry later."
  else
    echo "WARN Eval server check: ${check_out}"
  fi
else
  echo "WARN Cannot reach eval server ${TOOLATHLON_SERVER_HOST}:${TOOLATHLON_SERVER_PORT} (network?)"
fi

echo "=========================================="
if [[ "${errors}" -gt 0 ]]; then
  echo "Preflight finished with ${errors} blocking issue(s)."
  exit 1
fi
echo "Preflight passed. Run: ${TOOLATHLON_ROOT}/run_toolathlon_full_eval.sh"
exit 0
