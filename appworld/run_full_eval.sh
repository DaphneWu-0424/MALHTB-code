#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/common.sh
source "${SCRIPT_DIR}/scripts/lib/common.sh"

GPU="${GPU:-4,5,6,7}"
export CUDA_VISIBLE_DEVICES="${GPU}"
IFS=',' read -ra _gpus <<< "${GPU}"
export TENSOR_PARALLEL_SIZE="${#_gpus[@]}"

DATASETS="${DATASETS:-test_normal}"

AGENT="simplified_react_code_agent"
CREATOR="alibaba"
MODEL_SLUG="qwen3-4b-thinking-2507"
EXPERIMENT_PREFIX="${AGENT}/${CREATOR}/${MODEL_SLUG}"

require_appworld_env
require_vllm_env
activate_appworld_env
export_appworld_runtime

if [ ! -d "${APPWORLD_ROOT}/data/tasks" ]; then
  echo "错误: 未找到 AppWorld 数据，请先运行 scripts/setup_env.sh"
  exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
  echo "错误: 模型路径不存在: ${MODEL_PATH}"
  exit 1
fi

stop_vllm() {
  if [ -f "${VLLM_PID_FILE}" ]; then
    pid="$(cat "${VLLM_PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      echo "停止 vLLM (pid=${pid})"
      kill "${pid}" || true
      wait "${pid}" 2>/dev/null || true
    fi
    rm -f "${VLLM_PID_FILE}"
  fi
}

run_split() {
  local dataset="$1"
  local experiment_name="${EXPERIMENT_PREFIX}/${dataset}"
  local config="${APPWORLD_PROJECT_DIR}/experiments/configs/${experiment_name}.jsonnet"
  local run_log="${LOG_DIR}/run_${MODEL_SLUG}_${dataset}.log"

  echo ""
  echo "========================================"
  echo "运行 AppWorld 官方 ReAct Agent | ${dataset}"
  echo "实验名: ${experiment_name}"
  echo "配置: ${config}"
  echo "========================================"

  python "${APPWORLD_PROJECT_DIR}/malhtb_appworld/run_experiment.py" \
    --config "${config}" \
    2>&1 | tee "${run_log}"

  echo ""
  echo "评估 ${dataset} ..."
  python "${APPWORLD_PROJECT_DIR}/malhtb_appworld/evaluate_experiment.py" \
    "${experiment_name}" "${dataset}" \
    2>&1 | tee "${LOG_DIR}/eval_${MODEL_SLUG}_${dataset}.log"
}

trap stop_vllm EXIT

echo "=== AppWorld 完整测评 ==="
echo "模型: ${MODEL_PATH}"
echo "Agent: ${AGENT} (官方 simplified ReAct Code Agent)"
echo "数据集: ${DATASETS}"
echo "AppWorld 环境: ${APPWORLD_ENV_NAME}"
echo "vLLM 环境: ${VLLM_ENV_NAME} (GPU ${GPU}, TP=${TENSOR_PARALLEL_SIZE}, port ${VLLM_PORT})"
echo "vLLM max_model_len=${MAX_MODEL_LEN} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
echo "APPWORLD_ROOT: ${APPWORLD_ROOT}"
echo "日志目录: ${LOG_DIR}"

"${SCRIPT_DIR}/scripts/start_vllm_server.sh"

for DATASET in ${DATASETS}; do
  run_split "${DATASET}"
done

echo ""
echo "=== 测评完成 ==="
echo "结果目录: ${APPWORLD_ROOT}/experiments/outputs/${EXPERIMENT_PREFIX}/"
echo "汇总报告:"
for DATASET in ${DATASETS}; do
  report="${APPWORLD_ROOT}/experiments/outputs/${EXPERIMENT_PREFIX}/${DATASET}/evaluations/${DATASET}.txt"
  if [ -f "${report}" ]; then
    echo "--- ${DATASET} ---"
    cat "${report}"
  fi
done
