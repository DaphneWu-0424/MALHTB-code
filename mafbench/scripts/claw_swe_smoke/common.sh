#!/usr/bin/env bash
# Shared helpers for Claw-SWE-Bench smoke runs (local Qwen3-4B via vLLM).
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_ENV="${MAFBENCH_ROOT}/configs/claw_swe_bench.env"
if [[ -f "${CONFIG_ENV}" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "${CONFIG_ENV}"
  set +a
  if ! grep -q '^GPU_MEMORY_UTILIZATION=' "${CONFIG_ENV}"; then
    GPU_MEMORY_UTILIZATION=""
  fi
fi

CLAW_SWE_ROOT="${CLAW_SWE_ROOT:-${MAFBENCH_ROOT}/repos/claw-swe-bench}"
CLAW_RUNTIME_ROOT="${CLAW_RUNTIME_ROOT:-${MAFBENCH_ROOT}/claw-runtimes}"
GA_HOST_REPO_PATH="${GA_HOST_REPO_PATH:-${CLAW_RUNTIME_ROOT}/GenericAgent}"
GA_HOST_ENV_PATH="${GA_HOST_ENV_PATH:-${CLAW_RUNTIME_ROOT}/genericagent-env}"
CLAW_BIN_DIR="${CLAW_RUNTIME_ROOT}/bin"
OPENCLAW_HOST_IMAGE="${OPENCLAW_HOST_IMAGE:-sweb.eval.x86_64.django__django-9296:latest}"
LOG_DIR="${MAFBENCH_ROOT}/logs/claw_swe_smoke"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-claw-swe-bench}"
VLLM_CONDA_ENV="${VLLM_CONDA_ENV:-malhtb-mafbench}"

MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

# Resolve MAX_MODEL_LEN: "auto" (default) reads max_position_embeddings from model config.
resolve_max_model_len() {
  local configured="${1:-auto}"
  if [[ -n "${configured}" && "${configured}" != "auto" ]]; then
    echo "${configured}"
    return 0
  fi
  python3 - <<PY
import json
from pathlib import Path
p = Path("${MODEL_PATH}") / "config.json"
fallback = 131072
if not p.exists():
    print(fallback)
    raise SystemExit
cfg = json.loads(p.read_text(encoding="utf-8"))
for key in ("max_position_embeddings", "max_seq_len", "model_max_length"):
    v = cfg.get(key)
    if isinstance(v, int) and v > 0:
        print(v)
        raise SystemExit
print(fallback)
PY
}

MAX_MODEL_LEN="$(resolve_max_model_len "${MAX_MODEL_LEN:-auto}")"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
VLLM_READY_TIMEOUT="${VLLM_READY_TIMEOUT:-600}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
# Qwen3-4B weights (~8 GiB) + KV cache; see calc_gpu_memory_utilization.
MIN_GPU_FREE_MIB="${MIN_GPU_FREE_MIB:-15000}"
SMOKE_VLLM_STAGGER_SEC="${SMOKE_VLLM_STAGGER_SEC:-120}"

SMOKE_INSTANCE_FILE="${CLAW_SWE_ROOT}/config/smoke_instances.txt"
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-1200}"
SMOKE_MAX_TURNS="${SMOKE_MAX_TURNS:-40}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

mkdir -p "${LOG_DIR}"

activate_conda() {
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  set +u
  conda activate "${CONDA_ENV_NAME}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

export_claw_paths() {
  export CLAW_PYTHON_HOME="${CLAW_PYTHON_HOME:-}"
  export HERMES_ENV_PATH NANOBOT_ENV_PATH
  # Container mount targets — must stay fixed; host paths are GA_HOST_* only.
  export GA_REPO_PATH="/opt/genericagent"
  export GA_ENV_PATH="/opt/genericagent-env"
  export GA_HOST_REPO_PATH GA_HOST_ENV_PATH ZEROCLAW_BIN
  export OPENCLAW_NODE_BIN OPENCLAW_MODULE_DIR OPENCLAW_STATE_DIR OPENCLAW_CLI_TIMEOUT
  export SWEBENCH_VENV SWEBENCH_WORK_DIR
  export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
  export PATH="${CLAW_BIN_DIR}:${PATH}"
}

smoke_instance_id() {
  grep -v '^[[:space:]]*#' "${SMOKE_INSTANCE_FILE}" | grep -v '^[[:space:]]*$' | head -1
}

ensure_swe_docker_image() {
  local instance_id image epoch_image lockfile="${LOG_DIR}/.swe_image_pull.lock"
  instance_id="$(smoke_instance_id)"
  image="sweb.eval.x86_64.${instance_id}:latest"
  epoch_image="ghcr.io/epoch-research/swe-bench.eval.x86_64.${instance_id}:latest"
  if docker image inspect "${image}" >/dev/null 2>&1; then
    OPENCLAW_HOST_IMAGE="${image}"
    return 0
  fi
  (
    flock -w 600 9 || { echo "ERROR: timed out waiting for SWE image lock"; exit 1; }
    if docker image inspect "${image}" >/dev/null 2>&1; then
      exit 0
    fi
    echo "SWE image ${image} missing locally; tagging from ${epoch_image} ..."
    if docker image inspect "${epoch_image}" >/dev/null 2>&1; then
      docker tag "${epoch_image}" "${image}"
      exit 0
    fi
    docker pull "${epoch_image}"
    docker tag "${epoch_image}" "${image}"
  ) 9>"${lockfile}"
  OPENCLAW_HOST_IMAGE="${image}"
}

ensure_openclaw_helper_running() {
  local helper="openclaw-cli-helper-${USER:-root}"
  local uid gid
  uid="$(id -u)"
  gid="$(id -g)"
  if docker inspect "${helper}" >/dev/null 2>&1; then
    local helper_user
    helper_user="$(docker inspect --format '{{.Config.User}}' "${helper}" 2>/dev/null || true)"
    if [[ "${helper_user}" != "${uid}" ]]; then
      docker rm -f "${helper}" >/dev/null 2>&1 || true
    fi
  fi
  if ! docker inspect "${helper}" >/dev/null 2>&1; then
    docker run -d --name "${helper}" \
      -u "${uid}:${gid}" \
      -e HOME=/openclaw-home \
      -v "${OPENCLAW_MODULE_DIR}:/usr/lib/node_modules/openclaw:ro" \
      -v "${OPENCLAW_NODE_BIN}:/usr/bin/node:ro" \
      -v "${OPENCLAW_STATE_DIR}:/openclaw-home/.openclaw" \
      -v "/tmp/openclaw-swe-workspaces:/tmp/openclaw-swe-workspaces" \
      --entrypoint sleep \
      "${OPENCLAW_HOST_IMAGE}" infinity >/dev/null
  elif [[ -z "$(docker ps -q -f name="^${helper}$")" ]]; then
    docker start "${helper}" >/dev/null
  fi
}

ensure_openclaw_cli() {
  mkdir -p "${CLAW_BIN_DIR}" "${OPENCLAW_STATE_DIR}/agents" /tmp/openclaw-swe-workspaces
  fix_openclaw_state_permissions
  local wrapper="${CLAW_BIN_DIR}/openclaw"
  local helper="openclaw-cli-helper-${USER:-root}"
  local uid gid lockfile="${LOG_DIR}/.openclaw_helper.lock"
  uid="$(id -u)"
  gid="$(id -g)"

  (
    flock -w 120 9 || { echo "ERROR: timed out waiting for openclaw helper lock"; exit 1; }
    ensure_swe_docker_image
    ensure_openclaw_helper_running
  ) 9>"${lockfile}"

  cat >"${wrapper}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
helper="${helper}"
if [[ -z "\$(docker ps -q -f name="^\${helper}\$" 2>/dev/null || true)" ]]; then
  docker start "\${helper}" >/dev/null 2>&1 || {
    echo "openclaw: helper container not running; re-run smoke after: bash ${MAFBENCH_ROOT}/scripts/claw_swe_smoke/stop_claw_swe_smoke.sh && ensure_openclaw_cli" >&2
    exit 1
  }
fi
exec docker exec -u "${uid}:${gid}" -e HOME=/openclaw-home -i "\${helper}" \\
  node /usr/lib/node_modules/openclaw/openclaw.mjs "\$@"
EOF
  chmod +x "${wrapper}"
  fix_openclaw_state_permissions
}

fix_openclaw_state_permissions() {
  [[ -d "${OPENCLAW_STATE_DIR}" ]] || return 0
  if find "${OPENCLAW_STATE_DIR}" \( -user root -o ! -writable \) -print -quit 2>/dev/null | grep -q .; then
    docker run --rm \
      -v "${OPENCLAW_STATE_DIR}:${OPENCLAW_STATE_DIR}" \
      alpine chown -R "$(id -u):$(id -g)" "${OPENCLAW_STATE_DIR}" >/dev/null 2>&1 || true
  fi
  chmod -R u+rwX "${OPENCLAW_STATE_DIR}" 2>/dev/null || true
}

wait_vllm_ready() {
  local port="$1"
  local deadline=$((SECONDS + VLLM_READY_TIMEOUT))
  local attempt=0
  while (( SECONDS < deadline )); do
    attempt=$((attempt + 1))
    if probe_vllm "${port}"; then
      echo "vLLM ready on port ${port} (after ~${attempt} checks)"
      return 0
    fi
    if (( attempt % 12 == 0 )); then
      echo "still waiting for vLLM on port ${port} (${SECONDS}s elapsed)..."
    fi
    sleep 5
  done
  echo "ERROR: vLLM on port ${port} did not become ready within ${VLLM_READY_TIMEOUT}s"
  echo "       Check log: ${LOG_DIR}/vllm_qwen3_gpu*_p${port}_*.log"
  return 1
}

probe_vllm() {
  local port="$1"
  local url="http://${VLLM_HOST}:${port}"
  if command -v curl >/dev/null 2>&1; then
    curl -sf --connect-timeout 3 --max-time 5 "${url}/health" >/dev/null 2>&1 && return 0
    curl -sf --connect-timeout 3 --max-time 5 "${url}/v1/models" >/dev/null 2>&1 && return 0
  fi
  python3 - <<PY >/dev/null 2>&1
import urllib.request
for path in ("/health", "/v1/models"):
    try:
        urllib.request.urlopen("http://${VLLM_HOST}:${port}" + path, timeout=5)
        raise SystemExit(0)
    except Exception:
        pass
raise SystemExit(1)
PY
}

vllm_required_mib() {
  python3 - <<PY
max_len = int("${MAX_MODEL_LEN}")
model_mib = 8000
# Qwen3-4B GQA KV cache ~0.144 MiB/token (36 layers × 8 kv_heads × 128 dim × 2 bytes).
kv_mib = max(4096, int(max_len * 0.144) + 2048)
print(model_mib + kv_mib)
PY
}

calc_gpu_memory_utilization() {
  local gpu_id="$1"
  local mem_util="${GPU_MEMORY_UTILIZATION:-}"
  if [[ -n "${mem_util}" ]]; then
    echo "${mem_util}"
    return 0
  fi
  local used_mib free_mib total_mib
  read -r used_mib free_mib total_mib < <(
    nvidia-smi --query-gpu=memory.used,memory.free,memory.total \
      --format=csv,noheader,nounits -i "${gpu_id}" 2>/dev/null | head -1 | tr -d ' ' | tr ',' ' '
  )
  if [[ -z "${free_mib}" || -z "${total_mib}" ]]; then
    echo "0.45"
    return 0
  fi
  python3 - <<PY
free_mib = int("${free_mib}")
total_mib = int("${total_mib}")
max_len = int("${MAX_MODEL_LEN}")
model_mib = 8000
kv_mib = max(4096, int(max_len * 0.144) + 2048)
need_mib = model_mib + kv_mib
# vLLM budgets gpu_memory_utilization * total VRAM (not free VRAM).
min_util = need_mib / total_mib
free_util = (free_mib - 512) / total_mib
util = max(min_util, min(0.90, free_util))
print(f"{util:.2f}")
PY
}

check_gpu_free() {
  local gpu_id="$1"
  local min_free_mib="${2:-${MIN_GPU_FREE_MIB}}"
  local need_mib
  need_mib="$(vllm_required_mib)"
  if (( min_free_mib < need_mib )); then
    min_free_mib="${need_mib}"
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  local used_mib free_mib total_mib
  read -r used_mib free_mib total_mib < <(
    nvidia-smi --query-gpu=memory.used,memory.free,memory.total \
      --format=csv,noheader,nounits -i "${gpu_id}" 2>/dev/null | head -1 | tr -d ' ' | tr ',' ' '
  )
  if [[ -z "${free_mib}" ]]; then
    return 0
  fi
  if (( free_mib < min_free_mib )); then
    echo "ERROR: GPU ${gpu_id} only has ${free_mib} MiB free (${used_mib}/${total_mib} MiB used)."
    echo "       Qwen3-4B vLLM (max_len=${MAX_MODEL_LEN}) needs >= ${min_free_mib} MiB free."
    echo "       Stop other jobs on this GPU or wait and retry."
    return 1
  fi
  local util
  util="$(calc_gpu_memory_utilization "${gpu_id}")"
  local budget_mib
  budget_mib="$(python3 - <<PY
total = int("${total_mib}")
util = float("${util}")
print(int(total * util))
PY
)"
  if (( budget_mib > free_mib + 512 )); then
    echo "ERROR: GPU ${gpu_id} cannot satisfy vLLM budget (need ~${budget_mib} MiB, free ${free_mib} MiB)."
    echo "       Computed gpu_memory_utilization=${util} is incompatible with shared GPU memory."
    return 1
  fi
  return 0
}

wait_gpu_free() {
  local gpu_id="$1"
  local max_wait="${2:-300}"
  local deadline=$((SECONDS + max_wait))
  while (( SECONDS < deadline )); do
    if check_gpu_free "${gpu_id}"; then
      return 0
    fi
    echo "GPU ${gpu_id} not ready; retrying in 30s..."
    sleep 30
  done
  check_gpu_free "${gpu_id}"
}

find_listener_pid() {
  local port="$1"
  local pid=""
  if command -v fuser >/dev/null 2>&1; then
    pid="$(fuser -n tcp "${port}" 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+$' | head -1 || true)"
  fi
  if [[ -z "${pid}" ]] && command -v ss >/dev/null 2>&1; then
    pid="$(ss -tlnp 2>/dev/null | grep -E ":${port}([^0-9]|$)" | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | head -1 || true)"
  fi
  if [[ -n "${pid}" ]]; then
    echo "${pid}"
  fi
}

start_vllm_on_gpu() {
  local gpu_id="$1"
  local port="$2"
  local pid_file="${LOG_DIR}/vllm_qwen3_gpu${gpu_id}_p${port}.pid"
  local log_file="${LOG_DIR}/vllm_qwen3_gpu${gpu_id}_p${port}_$(date +%Y%m%d_%H%M%S).log"

  wait_gpu_free "${gpu_id}" "${VLLM_GPU_WAIT_SEC:-300}" || return 1

  if probe_vllm "${port}"; then
    local live_pid
    live_pid="$(find_listener_pid "${port}" || true)"
    echo "Reusing existing vLLM on port ${port} pid=${live_pid:-unknown}"
    [[ -n "${live_pid}" ]] && echo "${live_pid}" >"${pid_file}"
    return 0
  fi

  if [[ -f "${pid_file}" ]]; then
    local old_pid
    old_pid="$(tr -d ' \n' <"${pid_file}")"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      kill "${old_pid}" 2>/dev/null || true
      sleep 2
      kill -9 "${old_pid}" 2>/dev/null || true
    fi
    rm -f "${pid_file}"
  fi

  local mem_util
  mem_util="$(calc_gpu_memory_utilization "${gpu_id}")"
  echo "Starting vLLM (${VLLM_CONDA_ENV}) GPU=${gpu_id} port=${port} util=${mem_util} max_len=${MAX_MODEL_LEN} log=${log_file}"
  local vllm_bin="${CONDA_BASE}/envs/${VLLM_CONDA_ENV}/bin/vllm"
  if [[ ! -x "${vllm_bin}" ]]; then
    echo "ERROR: vLLM not found at ${vllm_bin}"
    return 1
  fi
  local -a vllm_extra=()
  if [[ "${VLLM_ENFORCE_EAGER}" == "1" ]]; then
    vllm_extra+=(--enforce-eager)
  fi
  if [[ "${VLLM_ENABLE_TOOL_CALLING:-1}" == "1" ]]; then
    vllm_extra+=(--enable-auto-tool-choice --tool-call-parser "${VLLM_TOOL_CALL_PARSER:-hermes}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu_id}" nohup "${vllm_bin}" serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${VLLM_HOST}" \
    --port "${port}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${mem_util}" \
    --trust-remote-code \
    "${vllm_extra[@]}" \
    >"${log_file}" 2>&1 &
  echo $! >"${pid_file}"
  if ! wait_vllm_ready "${port}"; then
    local listener
    listener="$(find_listener_pid "${port}" || true)"
    [[ -n "${listener}" ]] && kill "${listener}" 2>/dev/null || true
    rm -f "${pid_file}"
    if grep -q "No available memory for the cache blocks" "${log_file}" 2>/dev/null; then
      echo "HINT: KV cache OOM — ensure GPU is idle (bash stop_claw_swe_smoke.sh) or set GPU_MEMORY_UTILIZATION in configs/claw_swe_bench.env"
    fi
    return 1
  fi
  local listener_pid
  listener_pid="$(find_listener_pid "${port}" || true)"
  [[ -n "${listener_pid}" ]] && echo "${listener_pid}" >"${pid_file}"
}

# Agents run inside SWE-bench Docker; reach host vLLM via host gateway.
vllm_docker_base() {
  local port="$1"
  echo "http://host.docker.internal:${port}/v1"
}

write_smoke_claw_configs() {
  local port="$1"
  local claw="${2:-}"
  local api_base
  api_base="$(vllm_docker_base "${port}")"
  local cfg_root="${CLAW_SWE_ROOT}/claw_configs"

  case "${claw}" in
    hermes)
      mkdir -p "${cfg_root}/hermes"
      cat >"${cfg_root}/hermes/config.yaml" <<EOF
model:
  default: "${SERVED_MODEL_NAME}"
  provider: "vllm-local"
  context_length: 64000
custom_providers:
  - name: "vllm-local"
    base_url: "${api_base}"
    api_key: "EMPTY"
    api_mode: "chat_completions"
    context_length: ${MAX_MODEL_LEN}
agent:
  max_turns: ${SMOKE_MAX_TURNS}
terminal:
  backend: "local"
  timeout: 180
compression:
  enabled: true
  threshold: 0.45
  target_ratio: 0.15
  protect_last_n: 8
auxiliary:
  compression:
    provider: "vllm-local"
    model: "${SERVED_MODEL_NAME}"
    base_url: "${api_base}"
    api_key: "EMPTY"
    timeout: 180
approvals:
  mode: "off"
display:
  show_reasoning: false
  streaming: false
EOF
      ;;
    nanobot)
      mkdir -p "${cfg_root}/nanobot"
      cat >"${cfg_root}/nanobot/config.json" <<EOF
{
  "providers": {
    "vllm": {
      "api_key": "EMPTY",
      "api_base": "${api_base}"
    }
  },
  "agents": {
    "defaults": {
      "model": "${SERVED_MODEL_NAME}",
      "provider": "vllm",
      "maxToolIterations": ${SMOKE_MAX_TURNS}
    }
  },
  "tools": {
    "web": { "enable": false },
    "restrictToWorkspace": false
  }
}
EOF
      ;;
    zeroclaw)
      mkdir -p "${cfg_root}/zeroclaw"
      cat >"${cfg_root}/zeroclaw/config.toml" <<EOF
schema_version = 2
[autonomy]
level = "full"
allowed_commands = ["*"]
workspace_only = false
block_high_risk_commands = false
max_actions_per_hour = 99999
[security.sandbox]
enabled = false
[agent]
max_tool_iterations = ${SMOKE_MAX_TURNS}
max_context_tokens = ${MAX_MODEL_LEN}
[providers]
fallback = "custom:${api_base}"
[providers.models."custom:${api_base}"]
api_key = "EMPTY"
model = "${SERVED_MODEL_NAME}"
wire_api = "chat_completions"
timeout_secs = 300
[shell_tool]
timeout_secs = 180
EOF
      ;;
    generic)
      mkdir -p "${cfg_root}/generic"
      cat >"${cfg_root}/generic/mykey.py" <<EOF
import os
native_oai_config_qwen3_local = {
    'name': 'qwen3-4b-local',
    'apikey': os.environ.get('OPENAI_API_KEY', 'EMPTY'),
    'apibase': '${api_base}',
    'model': '${SERVED_MODEL_NAME}',
    'max_retries': 3,
    'connect_timeout': 10,
    'read_timeout': 180,
}
EOF
      ;;
    openclaw)
      write_openclaw_models "${port}"
      ;;
    *)
      echo "WARN: write_smoke_claw_configs: unknown claw=${claw}, skipping config write"
      ;;
  esac
}

write_openclaw_models() {
  local port="$1"
  local state_dir="${OPENCLAW_STATE_DIR:-${MAFBENCH_ROOT}/claw-runtimes/openclaw-state}"
  mkdir -p "${state_dir}/agents"
  local api_base
  api_base="$(vllm_docker_base "${port}")"
  fix_openclaw_state_permissions
  python3 - <<PY
import json
from pathlib import Path
p = Path("${state_dir}") / "openclaw.json"
data = {}
if p.exists():
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        data = {}
data.setdefault("agents", {"list": []})
data["models"] = {
    "providers": {
        "vllm-local": {
            "baseUrl": "${api_base}",
            "apiKey": "EMPTY",
            "api": "openai-completions",
            "models": [
                {"id": "${SERVED_MODEL_NAME}", "name": "${SERVED_MODEL_NAME}"}
            ],
        }
    }
}
p.write_text(json.dumps(data, indent=2), encoding="utf-8")
PY
  fix_openclaw_state_permissions
}

run_claw_swe_smoke() {
  local claw="$1"
  local gpu_id="$2"
  local port="$3"
  local run_id="${4:-smoke_${claw}_gpu${gpu_id}_$(date +%Y%m%d_%H%M%S)}"

  if ! grep -q '^GPU_MEMORY_UTILIZATION=' "${CONFIG_ENV}" 2>/dev/null; then
    GPU_MEMORY_UTILIZATION=""
  fi

  activate_conda
  export_claw_paths
  ensure_swe_docker_image
  if [[ "${claw}" == "openclaw" ]]; then
    ensure_openclaw_cli
    fix_openclaw_state_permissions
  fi
  start_vllm_on_gpu "${gpu_id}" "${port}"
  write_smoke_claw_configs "${port}" "${claw}"

  cd "${CLAW_SWE_ROOT}"
  export PYTHONPATH="${CLAW_SWE_ROOT}:${PYTHONPATH:-}"
  export OPENAI_API_BASE="http://127.0.0.1:${port}/v1"

  local -a infer_cmd=(
    python3 run_infer.py
    --claw "${claw}"
    --dataset verified
    --run_id "${run_id}"
    --instance_file "${SMOKE_INSTANCE_FILE}"
    --model "${SERVED_MODEL_NAME}"
    --timeout "${SMOKE_TIMEOUT}"
    --max_turns "${SMOKE_MAX_TURNS}"
    --workers 1
  )
  if [[ "${claw}" == "generic" ]]; then
    infer_cmd+=(--llm_no 0)
  fi
  if [[ "${claw}" == "openclaw" ]]; then
    infer_cmd+=(--model "vllm-local/${SERVED_MODEL_NAME}")
  fi

  echo "========== Claw-SWE-Bench smoke: claw=${claw} gpu=${gpu_id} vllm_port=${port} run_id=${run_id} =========="
  "${infer_cmd[@]}"

  local pred="artifacts/${run_id}/predictions.jsonl"
  if [[ "${SKIP_SMOKE_EVAL:-1}" == "1" ]]; then
    echo "SKIP_SMOKE_EVAL=1, skipping run_eval"
  elif [[ ! -s "${pred}" ]]; then
    echo "WARN: empty or missing ${pred}, skipping run_eval"
  else
    echo "========== Inference done; optional eval =========="
    python3 run_eval.py \
      --predictions "${pred}" \
      --dataset_name princeton-nlp/SWE-bench_Verified \
      --run_id "${run_id}" \
      || echo "WARN: run_eval failed (check SWEBENCH_VENV / Docker images / network)"
  fi
}
