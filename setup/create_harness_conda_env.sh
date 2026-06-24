#!/usr/bin/env bash
# Install harness integration dependencies into an existing conda env.
set -euo pipefail

MALHTB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-mafbench}"

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set +u
conda activate "${CONDA_ENV_NAME}"
set -u

bash "${MALHTB_ROOT}/mafbench/scripts/setup_harness_repos.sh"
pip install -r "${MALHTB_ROOT}/harnesses/requirements.txt" -i https://pypi.org/simple

python - <<'PY'
from harnesses import get_harness_adapter, list_harness_names
for name in list_harness_names():
    get_harness_adapter(name)
print("Harness adapters OK:", ", ".join(list_harness_names()))
PY

echo "============================================================"
echo "Harness deps installed in '${CONDA_ENV_NAME}'."
echo "Official repos: mafbench/repos/ (see mafbench/configs/harnesses.yaml)"
echo "Run eval with: CONDA_ENV_NAME=${CONDA_ENV_NAME} bash scripts/run_harness_eval_parallel.sh"
echo "============================================================"
