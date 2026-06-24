#!/usr/bin/env bash
# Create conda environment malhtb-mafbench and install MAFBench dependencies.
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPO_DIR="${MAFBENCH_ROOT}/repos/MAFBench"
mkdir -p "${MAFBENCH_ROOT}/logs"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-mafbench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"; then
  echo "Conda env '${CONDA_ENV_NAME}' already exists — reinstalling packages."
else
  echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.12, conda-forge) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.12.3 pip -c conda-forge --override-channels
fi

set +u
conda activate "${CONDA_ENV_NAME}"
set -u

conda install -y -c conda-forge libstdcxx-ng=14.2.0 gxx_linux-64 || true
set +u
conda activate "${CONDA_ENV_NAME}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

pip install -U pip setuptools wheel

# PyTorch + vLLM for Qwen3-Thinking (requires vLLM >= 0.8.5 for Qwen3ForCausalLM)
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "vllm==0.8.5.post1" --no-deps -i https://pypi.org/simple
pip install cachetools compressed-tensors==0.9.3 depyf lark lm-format-enforcer \
  numba==0.61.2 prometheus-fastapi-instrumentator py-cpuinfo python-multipart \
  "gguf>=0.13.0" "llguidance>=0.7.9,<0.8.0" python-json-logger \
  opentelemetry-api==1.26.0 opentelemetry-sdk==1.26.0 \
  opentelemetry-exporter-otlp==1.26.0 "opentelemetry-semantic-conventions-ai>=0.4.1,<0.5.0" \
  xgrammar==0.1.18 transformers==4.55.4 tokenizers==0.21.4 huggingface-hub==0.34.4 \
  -i https://pypi.org/simple

if [[ ! -f "${REPO_DIR}/requirements.txt" ]]; then
  echo "MAFBench repo missing. Cloning ..."
  bash "${MAFBENCH_ROOT}/scripts/setup_repos.sh"
fi

conda install -y -c conda-forge scipy scikit-learn openblas numpy=2.3.2 pandas matplotlib onnxruntime pyarrow

echo "Installing MAFBench Python dependencies ..."
pip install onnxruntime==1.22.0 -i https://pypi.org/simple 2>/dev/null || true
pip install crewai==0.175.0 --no-deps -i https://pypi.org/simple
pip install -r "${MAFBENCH_ROOT}/setup/requirements_malhtb.txt" -i https://pypi.org/simple || {
  echo "Some optional packages failed; continuing with core imports check ..."
}
pip install json5 portalocker==2.7.0 json-repair==0.25.2 -i https://pypi.org/simple 2>/dev/null || true

# Verify core imports
python - <<'PY'
import crewai, langgraph, langchain_openai, chromadb, pandas, concordia
import openagents
from autogen import AssistantAgent
print("Core MAFBench imports OK")
PY

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "Activate: conda activate ${CONDA_ENV_NAME}"
echo "One-click eval: ${MAFBENCH_ROOT}/run_mafbench_full_eval.sh"
echo "============================================================"
