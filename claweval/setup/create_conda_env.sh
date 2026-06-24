#!/usr/bin/env bash
# Create conda environment malhtb-claweval and install ClawEval + vLLM dependencies.
set -euo pipefail

CLAWEVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPO_DIR="${CLAWEVAL_ROOT}/repos/claw-eval"
mkdir -p "${CLAWEVAL_ROOT}/logs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-claweval}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.11) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.11 pip -c conda-forge --override-channels
fi

set +u
conda activate "${CONDA_ENV_NAME}"
set -u

conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 || true
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install -U pip setuptools wheel

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "vllm==0.8.5.post1" --no-deps -i https://pypi.org/simple
pip install cachetools psutil sentencepiece requests tqdm blake3 py-cpuinfo \
  "transformers>=4.51.1,<5.0" "huggingface-hub[hf_xet]>=0.30.0,<1.0" "tokenizers>=0.21.1,<0.22" protobuf \
  "fastapi[standard]>=0.115.0" aiohttp "openai>=1.52.0" "pydantic>=2.9" prometheus_client pillow \
  "prometheus-fastapi-instrumentator>=7.0.0" tiktoken "lm-format-enforcer>=0.10.11,<0.11" \
  "llguidance>=0.7.9,<0.8.0" outlines==0.1.11 lark==1.2.2 xgrammar==0.1.18 typing_extensions \
  filelock partial-json-parser pyzmq msgspec "gguf>=0.13.0" importlib_metadata pyyaml httpx \
  -i https://pypi.org/simple

if [[ ! -d "${REPO_DIR}/src/claw_eval" ]]; then
  bash "${CLAWEVAL_ROOT}/scripts/setup_repos.sh"
fi

pip install -e "${REPO_DIR}[sandbox,web,mock]"
claw-eval --help >/dev/null

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "One-click ClawEval eval: ${CLAWEVAL_ROOT}/run_claweval_full_eval.sh"
echo "============================================================"
