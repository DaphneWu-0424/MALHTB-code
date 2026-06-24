#!/usr/bin/env bash
# Stop Claw-SWE-Bench smoke jobs (vLLM + run_infer + eval containers).
# Does NOT kill unrelated GPU workloads (e.g. RSE Phi-4 jobs).
set -euo pipefail

LOG_DIR="/home/test/test12/songzijun/MALHTB/mafbench/logs/claw_swe_smoke"
CLAW_SWE_ROOT="/home/test/test12/songzijun/MALHTB/mafbench/repos/claw-swe-bench"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
MODEL_PATH="${MODEL_PATH:-/home/test/test12/models/Qwen3-4B-Thinking-2507}"
SMOKE_PORTS=(8310 8311 8314 8315 8316 8317)

log() { echo "[stop-claw-swe] $*"; }

kill_pid() {
  local pid="$1"
  local label="$2"
  if [[ -z "${pid}" ]] || ! [[ "${pid}" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    log "kill ${label} pid=${pid}"
    kill "${pid}" 2>/dev/null || true
    sleep 1
    kill -9 "${pid}" 2>/dev/null || true
  fi
}

is_smoke_vllm_cmd() {
  local cmd="$1"
  [[ "${cmd}" == *"vllm serve"* ]] || [[ "${cmd}" == *"vllm.entrypoints"* ]] || return 1
  [[ "${cmd}" == *"Qwen3-4B-Thinking-2507"* ]] || [[ "${cmd}" == *"${MODEL_PATH}"* ]] || return 1
  for port in "${SMOKE_PORTS[@]}"; do
    [[ "${cmd}" == *"--port ${port}"* ]] || [[ "${cmd}" == *"--port=${port}"* ]] && return 0
  done
  return 1
}

# 1) PID files
if [[ -d "${LOG_DIR}" ]]; then
  for pf in "${LOG_DIR}"/vllm_qwen3_gpu*.pid; do
    [[ -f "${pf}" ]] || continue
    kill_pid "$(tr -d ' \n' <"${pf}")" "$(basename "${pf}")"
    rm -f "${pf}"
  done
fi

# 2) Processes by command line
while read -r pid cmd; do
  [[ -n "${pid}" ]] || continue
  if [[ "${cmd}" == *"claw_swe_smoke"* ]] \
    || [[ "${cmd}" == *"run_all_nohup.sh"* ]] \
    || [[ "${cmd}" == *"run_openclaw_gpu"* ]] \
    || [[ "${cmd}" == *"run_hermes_gpu"* ]] \
    || [[ "${cmd}" == *"run_nanobot_gpu"* ]] \
    || [[ "${cmd}" == *"run_zeroclaw_gpu"* ]] \
    || [[ "${cmd}" == *"run_generic_gpu"* ]] \
    || [[ "${cmd}" == *"${CLAW_SWE_ROOT}/run_infer.py"* ]] \
    || [[ "${cmd}" == *"${CLAW_SWE_ROOT}/run_eval.py"* ]] \
    || is_smoke_vllm_cmd "${cmd}"; then
    kill_pid "${pid}" "smoke:${cmd:0:80}"
  fi
done < <(ps -u "$(id -un)" -o pid=,cmd= 2>/dev/null || true)

# 3) Listeners on smoke ports (any owner)
for port in "${SMOKE_PORTS[@]}"; do
  if command -v fuser >/dev/null 2>&1; then
    for pid in $(fuser -n tcp "${port}" 2>/dev/null || true); do
      kill_pid "${pid}" "port_${port}"
    done
  fi
done

# 4) Stale SWE-bench eval containers from smoke instance
# 5) OpenClaw CLI helper (recreate with host uid on next ensure_openclaw_cli)
if command -v docker >/dev/null 2>&1; then
  helper="openclaw-cli-helper-${USER:-root}"
  if docker inspect "${helper}" >/dev/null 2>&1; then
    log "remove openclaw helper container ${helper}"
    docker rm -f "${helper}" >/dev/null 2>&1 || true
  fi
fi

if command -v docker >/dev/null 2>&1; then
  mapfile -t cids < <(docker ps -aq --filter ancestor=sweb.eval.x86_64.django__django-9296:latest 2>/dev/null || true)
  if ((${#cids[@]})); then
    log "remove ${#cids[@]} django__django-9296 container(s)"
    docker rm -f "${cids[@]}" >/dev/null 2>&1 || true
  fi
fi

log "smoke process check:"
left="$(ps -u "$(id -un)" -o pid=,cmd= 2>/dev/null | grep -E 'claw_swe_smoke|run_openclaw_gpu|run_hermes_gpu|run_nanobot_gpu|run_zeroclaw_gpu|run_generic_gpu|run_all_nohup|claw-swe-bench/run_infer|claw-swe-bench/run_eval|Qwen3-4B-Thinking-2507.*--port (8310|8311|8314|8315|8316|8317)' || true)"
if [[ -n "${left}" ]]; then
  echo "${left}"
else
  echo "  (none)"
fi

log "smoke ports:"
for port in "${SMOKE_PORTS[@]}"; do
  if curl -sf --connect-timeout 1 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
    echo "  port ${port}: still up"
  else
    echo "  port ${port}: down"
  fi
done

log "GPU free memory (need >= 15000 MiB per smoke GPU):"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv,noheader
fi
