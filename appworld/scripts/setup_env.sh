#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

CONDA_ROOT="${CONDA_BASE}"
ENV_NAME="${APPWORLD_ENV_NAME}"
VLLM_ENV="${VLLM_ENV_NAME}"

echo "=== MALHTB AppWorld 环境安装 ==="
echo "项目目录: ${PROJECT_DIR}"
echo "AppWorld 环境: ${ENV_NAME} (pydantic v1, 不含 vLLM)"
echo "vLLM 环境: ${VLLM_ENV} (复用 taubench, pydantic v2)"
echo "APPWORLD_ROOT: ${APPWORLD_ROOT}"

# shellcheck source=/dev/null
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[1/5] Conda 环境 ${ENV_NAME} 已存在，更新依赖..."
else
  echo "[1/5] 创建 conda 环境 ${ENV_NAME} (Python 3.12, conda-forge) ..."
  conda create -y -n "${ENV_NAME}" python=3.12 pip -c conda-forge --override-channels
fi

set +u
conda activate "${ENV_NAME}"
set -u

echo "[2/5] 安装 conda 运行时库 ..."
set +u
conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 scipy numpy openblas
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "[3/5] 安装 AppWorld 与 agent 依赖 (pydantic v1, 不安装 vLLM) ..."
pip install -U pip setuptools wheel
pip install -r "${PROJECT_DIR}/requirements.txt"
pip install "pydantic>=1.9,<2" "sqlmodel>=0.0.8,<0.0.11" "rich>=13,<14" --force-reinstall

# 清理旧版单环境安装遗留的 vLLM/torch，避免 pydantic 冲突
pip uninstall -y vllm torch torchvision torchaudio 2>/dev/null || true

export APPWORLD_ROOT
export PYTHONPATH="${PROJECT_DIR}/vendor:${PROJECT_DIR}:${PYTHONPATH:-}"
export APPWORLD_EXPERIMENT_PROMPTS_PATH="${PROJECT_DIR}/vendor/appworld_agents/prompts"
export APPWORLD_EXPERIMENT_CONFIGS_PATH="${PROJECT_DIR}/experiments/configs"
export APPWORLD_EXPERIMENT_CODE_PATH="${PROJECT_DIR}/vendor/appworld_agents/code"

echo "[4/5] 解压 AppWorld 加密代码 ..."
appworld install

mkdir -p "${APPWORLD_ROOT}"

if [ ! -d "${APPWORLD_ROOT}/data/tasks" ]; then
  echo "[5/5] 下载 AppWorld 数据集 ..."
  appworld download data --root "${APPWORLD_ROOT}"
else
  echo "[5/5] 检测到已有数据，跳过下载: ${APPWORLD_ROOT}/data"
fi

echo "[verify] 验证 AppWorld 环境 ..."
python - <<PY
import os
from malhtb_appworld.compat import install
install()
from appworld import load_task_ids
import appworld_agents
import pydantic
print("pydantic:", pydantic.__version__)
print("appworld_agents:", appworld_agents.__version__)
if os.path.isdir(os.path.join(os.environ["APPWORLD_ROOT"], "data", "tasks")):
    print("test_normal:", len(load_task_ids("test_normal")))
    print("test_challenge:", len(load_task_ids("test_challenge")))
PY

echo "[verify] 检查 vLLM 环境 (${VLLM_ENV}) ..."
if [[ -d "${CONDA_ROOT}/envs/${VLLM_ENV}" ]]; then
  set +u
  conda activate "${VLLM_ENV}"
  set -u
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  python -c "import vllm; print('vllm:', vllm.__version__)"
  set +u
  conda activate "${ENV_NAME}"
  set -u
else
  echo "警告: 未找到 ${VLLM_ENV}。请先运行 MALHTB/taubench/setup/create_conda_env.sh"
fi

echo "=== 环境安装完成 ==="
echo "架构: AppWorld (${ENV_NAME}) + vLLM (${VLLM_ENV}) 双环境，通过 HTTP API 通信"
echo "激活: conda activate ${ENV_NAME}"
echo "测评: bash ${PROJECT_DIR}/run_full_eval.sh"
echo "可选: GPU=2 VLLM_PORT=8123 bash ${PROJECT_DIR}/run_full_eval.sh"
