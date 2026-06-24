#!/usr/bin/env bash
# MAFBench 一键启动：环境检查 → vLLM → Multi-Agent Topology 评测
#
# 用法（前台）:
#   ./run_all_nohup.sh [GPU_ID]
#   ./run_all_nohup.sh 0
#
# 用法（后台 nohup，见脚本末尾说明）:
#   cd /home/test/test12/songzijun/MALHTB/mafbench
#   nohup bash run_all_nohup.sh 0 > logs/nohup_GPU0_mafbench.log 2>&1 &
#
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MAFBENCH_ROOT}/configs/qwen3_4b_thinking.env"

GPU_ID="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU_ID="${GPU_ID%%,*}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi

# 多卡并行时按 GPU 隔离 vLLM 端口与 PID 文件，避免互相抢占
export VLLM_PORT=$((8320 + GPU_ID))
export VLLM_API_BASE="http://${VLLM_HOST:-127.0.0.1}:${VLLM_PORT}/v1"
export OPENAI_API_BASE="${VLLM_API_BASE}"
export OPENAI_BASE_URL="${VLLM_API_BASE}"

LOG_DIR="${MAFBENCH_ROOT}/logs"
mkdir -p "${LOG_DIR}"
export VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}_gpu${GPU_ID}.pid"

echo "============================================================"
echo " MAFBench nohup launcher"
echo " Root:  ${MAFBENCH_ROOT}"
echo " GPU:   ${CUDA_VISIBLE_DEVICES}"
echo " vLLM:  ${VLLM_API_BASE}"
echo " PID:   ${VLLM_PID_FILE}"
echo " Time:  $(date -Iseconds)"
echo "============================================================"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARN: nvidia-smi not found; continuing anyway."
else
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader -i "${GPU_ID}" || true
fi

exec bash "${MAFBENCH_ROOT}/run_mafbench_full_eval.sh"
