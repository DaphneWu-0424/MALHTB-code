#!/usr/bin/env bash
# Create conda environment malhtb-taubench and install τ-bench dependencies.
set -euo pipefail

TAUBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
mkdir -p "${TAUBENCH_ROOT}/logs"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-taubench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if [[ -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Removing existing env '${CONDA_ENV_NAME}' for clean reinstall ..."
  rm -rf "${CONDA_BASE}/envs/${CONDA_ENV_NAME}"
fi

echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.12, conda-forge) ..."
conda create -y -n "${CONDA_ENV_NAME}" python=3.12 pip -c conda-forge --override-channels

set +u
conda activate "${CONDA_ENV_NAME}"
set -u

# CentOS 7 / old glibc + binary wheels (scipy via conda, not pip build)
set +u
conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 scipy "numpy>=1.26,<2.1"
set -u

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install -U pip setuptools wheel
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# vLLM 0.8.5+ (Qwen3ForCausalLM); install wheel then runtime deps (--no-deps avoids xformers build failure)
pip install "vllm==0.8.5.post1" --no-deps -i https://pypi.org/simple
pip install \
  cachetools psutil sentencepiece==0.2.0 "numpy>=1.26,<2.1" requests tqdm blake3 py-cpuinfo \
  "transformers>=4.51.1,<5.0" "huggingface-hub[hf_xet]>=0.30.0,<1.0" "tokenizers>=0.21.1,<0.22" protobuf \
  "fastapi[standard]>=0.115.0" aiohttp "openai>=1.52.0" "pydantic>=2.9" prometheus_client pillow \
  "prometheus-fastapi-instrumentator>=7.0.0" tiktoken "lm-format-enforcer>=0.10.11,<0.11" \
  "llguidance>=0.7.9,<0.8.0" outlines==0.1.11 lark==1.2.2 xgrammar==0.1.18 typing_extensions \
  filelock partial-json-parser pyzmq msgspec "gguf>=0.13.0" importlib_metadata \
  "mistral_common[opencv]>=1.5.4" "opencv-python-headless>=4.11.0" pyyaml six einops \
  compressed-tensors==0.9.3 depyf==0.18.0 cloudpickle watchfiles python-json-logger ninja \
  "opentelemetry-api==1.26.0" "opentelemetry-sdk==1.26.0" "opentelemetry-exporter-otlp==1.26.0" \
  "opentelemetry-semantic-conventions-ai==0.4.10" numba==0.61.2 python-multipart \
  -i https://pypi.org/simple

# τ²/τ³ official package (v1.0.0) + knowledge extra for banking_knowledge
pip install -e "${TAUBENCH_ROOT}/repos/tau2-bench[knowledge]"

# τ¹ legacy package
pip install mistralai anthropic google-generativeai termcolor -i https://pypi.org/simple
pip install -e "${TAUBENCH_ROOT}/repos/tau-bench"

python -c "import urllib.parse; import llguidance; import vllm; print('vllm', vllm.__version__)"
vllm serve --help >/dev/null
tau2 check-data

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "Activate: conda activate ${CONDA_ENV_NAME}"
echo "One-click τ³ eval: ${TAUBENCH_ROOT}/run_tau3_full_eval.sh"
echo "============================================================"
