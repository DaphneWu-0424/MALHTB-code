#!/usr/bin/env bash
# Create conda environment malhtb-datascibench and install DataSciBench + MetaGPT + vLLM.
set -euo pipefail

DATASCIBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPO_DIR="${DATASCIBENCH_ROOT}/repos/DataSciBench"
mkdir -p "${DATASCIBENCH_ROOT}/logs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-datascibench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.10) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.10 pip -c conda-forge --override-channels
fi

set +u
conda activate "${CONDA_ENV_NAME}"
set -u

conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 scipy numpy pandas matplotlib scikit-learn || true
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install -U pip setuptools wheel

if [[ ! -d "${REPO_DIR}/experiments" ]]; then
  bash "${DATASCIBENCH_ROOT}/scripts/setup_repos.sh"
fi

# Official: install MetaGPT from vendored submodule
pip install -e "${REPO_DIR}/MetaGPT"
pip install -r "${REPO_DIR}/requirements.txt"

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "vllm==0.8.5.post1" --no-deps -i https://pypi.org/simple
pip install cachetools psutil sentencepiece requests tqdm blake3 py-cpuinfo \
  numba==0.61.2 compressed-tensors==0.9.3 depyf python-multipart python-json-logger uvloop \
  "transformers>=4.51.1,<5.0" "huggingface-hub[hf_xet]>=0.30.0,<1.0" "tokenizers>=0.21.1,<0.22" protobuf \
  "fastapi[standard]>=0.115.0,<0.137" "starlette>=0.40.0,<0.47.0" aiohttp "openai>=1.52.0" "pydantic>=2.9" prometheus_client pillow \
  "prometheus-fastapi-instrumentator>=7.0.0,<8.0.0" tiktoken "lm-format-enforcer>=0.10.11,<0.11" \
  "llguidance>=0.7.9,<0.8.0" outlines==0.1.11 lark==1.2.2 xgrammar==0.1.18 typing_extensions \
  filelock partial-json-parser pyzmq msgspec "gguf>=0.13.0" importlib_metadata pyyaml \
  -i https://pypi.org/simple

python -c "import metagpt; print('MetaGPT OK')"

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "One-click DataSciBench eval: ${DATASCIBENCH_ROOT}/run_datascibench_full_eval.sh"
echo "============================================================"
