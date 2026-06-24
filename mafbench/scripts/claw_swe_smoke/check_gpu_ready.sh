#!/usr/bin/env bash
# Pre-flight: verify target GPUs have enough free memory for Qwen3-4B vLLM smoke.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

MIN_FREE_MIB="${MIN_FREE_MIB:-${MIN_GPU_FREE_MIB}}"
NEED_MIB="$(vllm_required_mib)"
if (( MIN_FREE_MIB < NEED_MIB )); then
  MIN_FREE_MIB="${NEED_MIB}"
fi

declare -A GPU_MAP=(
  [openclaw]=1
  [hermes]=2
  [nanobot]=3
  [zeroclaw]=6
  [generic]=7
)

ok=1
for claw in openclaw hermes nanobot zeroclaw generic; do
  gpu="${GPU_MAP[$claw]}"
  if check_gpu_free "${gpu}" "${MIN_FREE_MIB}"; then
    util="$(calc_gpu_memory_utilization "${gpu}")"
    read -r free used total < <(
      nvidia-smi --query-gpu=memory.free,memory.used,memory.total \
        --format=csv,noheader,nounits -i "${gpu}" | head -1 | tr -d ' ' | tr ',' ' '
    )
    echo "OK   GPU ${gpu} (${claw}): ${free}/${total} MiB free, vllm_util=${util}"
  else
    ok=0
  fi
done

if (( ok == 0 )); then
  echo
  echo "Other jobs still using GPU (not claw-swe):"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true
  exit 1
fi
