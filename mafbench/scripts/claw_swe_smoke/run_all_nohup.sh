#!/usr/bin/env bash
# Launch all 5 Claw-SWE-Bench smoke runs (one harness per GPU) in background.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAFBENCH_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_DIR="${MAFBENCH_ROOT}/logs/claw_swe_smoke"
mkdir -p "${LOG_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"

launch() {
  local name="$1"
  local script="$2"
  local delay="${3:-0}"
  local log="${LOG_DIR}/nohup_${name}_${TS}.log"
  if (( delay > 0 )); then
    echo "Scheduling ${name} in ${delay}s -> ${log}"
    nohup bash -c "sleep ${delay} && exec bash \"${script}\"" >"${log}" 2>&1 &
  else
    echo "Starting ${name} -> ${log}"
    nohup bash "${script}" >"${log}" 2>&1 &
  fi
  echo "  pid=$! log=${log}"
}

# Stagger vLLM startups (each load takes ~3–5 min on first run).
STAGGER="${SMOKE_VLLM_STAGGER_SEC:-120}"
launch openclaw_gpu0  "${SCRIPT_DIR}/run_openclaw_gpu0.sh" 0
launch hermes_gpu4    "${SCRIPT_DIR}/run_hermes_gpu4.sh"    "${STAGGER}"
launch nanobot_gpu5   "${SCRIPT_DIR}/run_nanobot_gpu5.sh"   "$(( STAGGER * 2 ))"
launch zeroclaw_gpu6  "${SCRIPT_DIR}/run_zeroclaw_gpu6.sh"  "$(( STAGGER * 3 ))"
launch generic_gpu7   "${SCRIPT_DIR}/run_generic_gpu7.sh"   "$(( STAGGER * 4 ))"

echo "All 5 smoke jobs submitted. Tail logs under: ${LOG_DIR}"
