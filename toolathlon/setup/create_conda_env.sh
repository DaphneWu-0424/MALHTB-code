#!/usr/bin/env bash
# Create conda environment malhtb-toolathlon (vLLM + Toolathlon eval client deps).
set -euo pipefail

TOOLATHLON_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPO_DIR="${TOOLATHLON_ROOT}/repos/Toolathlon"
mkdir -p "${TOOLATHLON_ROOT}/logs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-toolathlon}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if [[ ! -d "${CONDA_BASE}/envs/${CONDA_ENV_NAME}" ]]; then
  echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.12) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.12 pip -c conda-forge --override-channels
fi

# conda activate/deactivate hooks (gxx_linux-64) break under nounset on shell exit.
trap 'set +u' EXIT

set +u
conda activate "${CONDA_ENV_NAME}"

conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 cmake ninja || true
set +u
conda activate "${CONDA_ENV_NAME}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install -U pip setuptools wheel requests httpx websockets pyyaml openai typer

pip install numpy sentencepiece -i https://pypi.org/simple
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124 \
  --extra-index-url https://pypi.org/simple

conda install -y -c conda-forge scipy openblas numpy=2.3.2 || true
set +u
conda activate "${CONDA_ENV_NAME}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install "vllm==0.8.5.post1" --no-deps -i https://pypi.org/simple
pip install cachetools compressed-tensors==0.9.3 depyf==0.18.0 einops lark==1.2.2 \
  numba==0.61.2 opencv-python-headless python-json-logger ray scipy six \
  "mistral_common[opencv]>=1.5.4" \
  opentelemetry-api==1.26.0 opentelemetry-sdk==1.26.0 \
  opentelemetry-exporter-otlp==1.26.0 "opentelemetry-semantic-conventions-ai>=0.4.1,<0.5.0" \
  psutil sentencepiece requests tqdm blake3 py-cpuinfo \
  "transformers>=4.51.1,<5.0" "huggingface-hub[hf_xet]>=0.30.0,<1.0" "tokenizers>=0.21.1,<0.22" protobuf \
  "fastapi[standard]==0.136.3" aiohttp "openai>=1.52.0" "pydantic>=2.9" prometheus_client pillow \
  "prometheus-fastapi-instrumentator==7.1.0" tiktoken "lm-format-enforcer>=0.10.11,<0.11" \
  "llguidance>=0.7.9,<0.8.0" outlines==0.1.11 xgrammar==0.1.18 typing_extensions \
  filelock partial-json-parser pyzmq msgspec "gguf>=0.13.0" importlib_metadata watchfiles \
  -i https://pypi.org/simple

# xformers has no cp312 binary wheel; reuse malhtb-mafbench build when available.
if ! python -c "import xformers" 2>/dev/null; then
  MAFBENCH_XFORMERS="${CONDA_BASE}/envs/malhtb-mafbench/lib/python3.12/site-packages"
  if [[ -d "${MAFBENCH_XFORMERS}/xformers" ]]; then
    echo "Reusing xformers from malhtb-mafbench (no cp312 wheel available) ..."
    cp -a "${MAFBENCH_XFORMERS}/xformers" "${MAFBENCH_XFORMERS}/xformers-"*.dist-info "${CONDA_PREFIX}/lib/python3.12/site-packages/" 2>/dev/null || true
  else
    MAX_JOBS=8 pip install xformers==0.0.29.post2 --no-build-isolation -i https://pypi.org/simple || \
      echo "WARN: xformers not installed; vLLM may still run with reduced performance."
  fi
fi

if [[ ! -f "${REPO_DIR}/eval_client.py" ]]; then
  bash "${TOOLATHLON_ROOT}/scripts/setup_repos.sh"
fi

if [[ -f "${REPO_DIR}/requirements.txt" ]]; then
  pip install -r "${REPO_DIR}/requirements.txt" -i https://pypi.org/simple
fi

python - <<'PY'
import vllm, torch, openai
print(f"vllm {vllm.__version__}, torch {torch.__version__}, openai {openai.__version__}")
PY

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "Public eval (default): TOOLATHLON_EVAL_MODE=public"
echo "Local full eval:       TOOLATHLON_EVAL_MODE=local"
echo "One-click: ${TOOLATHLON_ROOT}/run_toolathlon_full_eval.sh"
echo "============================================================"
