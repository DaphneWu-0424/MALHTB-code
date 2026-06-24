#!/usr/bin/env bash
# MultiAgentBench 一键启动：环境检查 → patch → Docker → vLLM → 配置生成 → 官方评测
#
# 前台:
#   ./run_all_nohup.sh [GPU_IDS]
#   ./run_all_nohup.sh 6,7          # 双卡 tensor parallel
#   ./run_all_nohup.sh 1             # 单卡
#
# 后台 nohup（双卡 GPU6,7 示例）:
#   cd /home/test/test12/songzijun/MALHTB/multiagentbench
#   nohup env GPU=6,7 TENSOR_PARALLEL_SIZE=2 bash run_all_nohup.sh \
#     > logs/nohup_GPU67_multiagentbench.log 2>&1 &
#
# 可选环境变量:
#   RUN_MODE=official|harness     默认 official（官方 MARBLE 全场景）
#   SCENARIOS="research database"  限制场景
#   SKIP_DOCKER_PULL=1            跳过 Docker 镜像预拉取
#   SKIP_MINECRAFT_IF_UNAVAILABLE=1
#
set -euo pipefail

MAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MAB_ROOT}/configs/qwen3_4b_thinking.env"

GPU="${1:-${GPU:-${CUDA_VISIBLE_DEVICES:-1}}}"
export CUDA_VISIBLE_DEVICES="${GPU}"

if [[ -f "${CONFIG_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CONFIG_FILE}"
  set +a
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi

if [[ -z "${TENSOR_PARALLEL_SIZE:-}" ]]; then
  IFS=',' read -ra _gpus <<< "${GPU}"
  export TENSOR_PARALLEL_SIZE="${#_gpus[@]}"
fi

GPU_PRIMARY="${GPU%%,*}"
GPU_SLUG="${GPU//,/_}"

# 按首张 GPU 编号隔离 vLLM 端口，避免与 mafbench(8320+gpu) / 其他任务冲突
export VLLM_PORT=$((8310 + GPU_PRIMARY))
export VLLM_API_BASE="http://${VLLM_HOST:-127.0.0.1}:${VLLM_PORT}/v1"
export OPENAI_API_BASE="${VLLM_API_BASE}"
export OPENAI_BASE_URL="${VLLM_API_BASE}"

LOG_DIR="${MAB_ROOT}/logs"
mkdir -p "${LOG_DIR}"
export VLLM_PID_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}_gpu${GPU_SLUG}.pid"

TS="$(date +%Y%m%d_%H%M%S)"
EVAL_LOG="${LOG_DIR}/nohup_multiagentbench_${SERVED_MODEL_NAME:-Qwen3-4B-Thinking-2507}_${TS}.log"

echo "============================================================"
echo " MultiAgentBench nohup launcher"
echo " Root:     ${MAB_ROOT}"
echo " GPU:      ${CUDA_VISIBLE_DEVICES} (TP=${TENSOR_PARALLEL_SIZE})"
echo " vLLM:     ${VLLM_API_BASE}"
echo " PID file: ${VLLM_PID_FILE}"
echo " Mode:     ${RUN_MODE:-official}"
echo " Log:      ${EVAL_LOG}"
echo " Time:     $(date -Iseconds)"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  IFS=',' read -ra _gpus <<< "${GPU}"
  for _g in "${_gpus[@]}"; do
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader -i "${_g}" || true
  done
else
  echo "WARN: nvidia-smi not found; continuing anyway."
fi

bash "${MAB_ROOT}/scripts/run_pipeline.sh" 2>&1 | tee -a "${EVAL_LOG}"
