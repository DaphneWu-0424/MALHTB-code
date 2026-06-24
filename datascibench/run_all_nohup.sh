#!/usr/bin/env bash
# DataSciBench 一键启动：vLLM（双卡 TP）→ 生成 → 官方评测
#
# 前台:
#   ./run_all_nohup.sh
#   ./run_all_nohup.sh 2,3
#
# 后台 nohup（GPU2+3 双卡，覆盖固定日志）:
#   cd /home/test/test12/songzijun/MALHTB/datascibench
#   nohup bash run_all_nohup.sh 2,3 > logs/nohup_GPU23_datascibench.log 2>&1 &
#
set -euo pipefail

DATASCIBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${DATASCIBENCH_ROOT}/configs/qwen3_4b_thinking.env"

GPU="${1:-${GPU:-${CUDA_VISIBLE_DEVICES:-2,3}}}"
export CUDA_VISIBLE_DEVICES="${GPU}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi

# shellcheck source=scripts/lib/common.sh
source "${DATASCIBENCH_ROOT}/scripts/lib/common.sh"
apply_gpu_defaults

export DATASCIBENCH_EVAL_LOG="nohup_datascibench_${SERVED_MODEL_NAME}.log"

LOG_DIR="${DATASCIBENCH_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo " DataSciBench nohup launcher"
echo " Root:  ${DATASCIBENCH_ROOT}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES} (TP=${TENSOR_PARALLEL_SIZE})"
echo " vLLM:  ${VLLM_API_BASE}"
echo " PID:   ${VLLM_PID_FILE}"
echo " Time:  $(date -Iseconds)"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  IFS=',' read -ra _gpus <<< "${CUDA_VISIBLE_DEVICES}"
  for _g in "${_gpus[@]}"; do
    nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu \
      --format=csv,noheader -i "${_g}" || true
  done
fi

exec bash "${DATASCIBENCH_ROOT}/run_datascibench_full_eval.sh"
