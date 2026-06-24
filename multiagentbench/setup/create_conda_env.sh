#!/usr/bin/env bash
# Create conda environment malhtb-multiagentbench for MultiAgentBench / MARBLE.
set -euo pipefail

MAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-multiagentbench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
MARBLE_REPO="${MAB_ROOT}/repos/MARBLE"

mkdir -p "${MAB_ROOT}/logs"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"; then
  echo "Conda env '${CONDA_ENV_NAME}' already exists — refreshing packages."
else
  echo "Creating conda env '${CONDA_ENV_NAME}' (Python 3.11, conda-forge cpython) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.11 pip -c conda-forge --override-channels
fi

set +u
conda activate "${CONDA_ENV_NAME}"
# libstdcxx only — avoid gxx_linux-64 which can replace cpython with graalpy on this host
conda install -y -c conda-forge libstdcxx-ng=14.2.0 scipy scikit-learn
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
set -u

pip install -U pip setuptools wheel

if [[ ! -d "${MARBLE_REPO}/marble" ]]; then
  bash "${MAB_ROOT}/scripts/setup_repos.sh"
fi

# MARBLE official deps (pyproject.toml) + editable install
pip install \
  "beartype" "pydantic>=2.9.2" "litellm>=1.52.1" \
  "types-pyyaml" "types-requests" \
  "flask>=3.0.3" "javascript" "names" "levenshtein" "waitress>=3.0.1" \
  "beautifulsoup4>=4.12.3" "keybert>=0.8.5" "arxiv>=2.1.3" "bs4" \
  "pypdf2>=3.0.1" "tqdm>=4.67.0" "semanticscholar>=0.8.4" \
  "requests>=2.32.3" "psycopg2-binary>=2.9.10" "pymysql>=1.1.1" \
  "colorlog>=6.9.0" "pyyaml" "ruamel.yaml>=0.18.0"

pip install -e "${MARBLE_REPO}"

# Local patches for non-sudo docker (db scenario)
bash "${MAB_ROOT}/scripts/patch_marble_local.sh"

# vLLM serving uses the shared malhtb-taubench stack (already validated for Qwen3-Thinking)
VLLM_ENV="${VLLM_CONDA_ENV:-malhtb-taubench}"
if ! conda env list | awk '{print $1}' | grep -qx "${VLLM_ENV}"; then
  echo "ERROR: shared vLLM env '${VLLM_ENV}' not found."
  echo "Please run: ${MAB_ROOT}/../taubench/setup/create_conda_env.sh"
  exit 1
fi

python -c "import marble; print('marble import ok')"
python -c "from marble.engine.engine import Engine; print('engine import ok')"

echo "============================================================"
echo "Environment '${CONDA_ENV_NAME}' is ready."
echo "Activate: conda activate ${CONDA_ENV_NAME}"
echo "One-click eval: ${MAB_ROOT}/run_multiagentbench_full_eval.sh"
echo "============================================================"
