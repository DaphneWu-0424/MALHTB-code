#!/usr/bin/env bash
# Create malhtb-claw-swe-bench env + claw runtimes for Claw-SWE-Bench smoke eval.
# vLLM is served from the existing malhtb-mafbench env (already has Qwen3-4B vLLM).
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
CLAW_SWE_ROOT="${MAFBENCH_ROOT}/repos/claw-swe-bench"
RUNTIME_ROOT="${MAFBENCH_ROOT}/claw-runtimes"
CONFIG_ENV="${MAFBENCH_ROOT}/configs/claw_swe_bench.env"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-malhtb-claw-swe-bench}"
VLLM_CONDA_ENV="${VLLM_CONDA_ENV:-malhtb-mafbench}"
CONDA_BASE="${CONDA_BASE:-/home/test/test12/miniforge3}"
SMOKE_INSTANCE="django__django-9296"
EPOCH_IMAGE="ghcr.io/epoch-research/swe-bench.eval.x86_64.${SMOKE_INSTANCE}:latest"
LOCAL_IMAGE="sweb.eval.x86_64.${SMOKE_INSTANCE}:latest"

log() { echo "[claw-swe-setup] $*"; }

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

env_exists() {
  conda env list | awk 'NF {print $NF}' | grep -qx "${CONDA_BASE}/envs/$1"
}

if ! env_exists "${VLLM_CONDA_ENV}"; then
  log "ERROR: vLLM env '${VLLM_CONDA_ENV}' missing. Run: ${MAFBENCH_ROOT}/setup/create_conda_env.sh"
  exit 1
fi

if env_exists "${CONDA_ENV_NAME}"; then
  log "Conda env '${CONDA_ENV_NAME}' exists — refreshing packages."
else
  log "Creating conda env '${CONDA_ENV_NAME}' (Python 3.12) ..."
  conda create -y -n "${CONDA_ENV_NAME}" python=3.12.3 pip -c conda-forge --override-channels
fi

set +u
conda activate "${CONDA_ENV_NAME}"
set -u
export PIP_INDEX_URL=https://pypi.org/simple

log "Installing claw-swe-bench Python deps ..."
pip install -U pip setuptools wheel
pip install -r "${CLAW_SWE_ROOT}/requirements.txt" -i https://pypi.org/simple
pip install httpx openai anthropic docker -i https://pypi.org/simple

mkdir -p "${RUNTIME_ROOT}/bin" "${RUNTIME_ROOT}/npm" "${RUNTIME_ROOT}/openclaw-state" \
  "${RUNTIME_ROOT}/swebench-work" "${RUNTIME_ROOT}/.cache" "${MAFBENCH_ROOT}/logs/claw_swe_smoke"

log "Installing uv standalone Python 3.12 ..."
export UV_PYTHON_INSTALL_DIR="${RUNTIME_ROOT}/uv-python"
/home/test/test12/.local/bin/uv python install 3.12
PY312="$(find "${RUNTIME_ROOT}/uv-python" -path '*/bin/python3.12' -type f | sort | tail -1)"
if [[ -z "${PY312}" || ! -x "${PY312}" ]]; then
  log "ERROR: standalone Python 3.12 not found under ${RUNTIME_ROOT}/uv-python"
  exit 1
fi
CLAW_PYTHON_HOME="$(dirname "$(dirname "${PY312}")")"
log "PY312=${PY312}"
log "CLAW_PYTHON_HOME=${CLAW_PYTHON_HOME}"

install_venv_pkg() {
  local venv_path="$1"
  shift
  if [[ ! -x "${venv_path}/bin/python" ]]; then
    "${PY312}" -m venv "${venv_path}"
  fi
  "${venv_path}/bin/pip" install -U pip wheel -i https://pypi.org/simple
  "${venv_path}/bin/pip" install "$@" -i https://pypi.org/simple
}

log "Hermes -> ${RUNTIME_ROOT}/hermes-env"
install_venv_pkg "${RUNTIME_ROOT}/hermes-env" hermes-agent

log "NanoBot -> ${RUNTIME_ROOT}/nanobot-env"
install_venv_pkg "${RUNTIME_ROOT}/nanobot-env" nanobot-ai

log "GenericAgent ..."
GA_DIR="${RUNTIME_ROOT}/GenericAgent"
if [[ ! -f "${GA_DIR}/agentmain.py" ]]; then
  rm -rf "${GA_DIR}"
  if ! git clone --depth 1 https://github.com/lsdefine/GenericAgent.git "${GA_DIR}" 2>/dev/null; then
    log "git clone failed; downloading via ghproxy mirror ..."
    GA_CACHE="${RUNTIME_ROOT}/.cache/genericagent"
    mkdir -p "${GA_CACHE}"
    curl -fsSL --connect-timeout 30 --max-time 300 \
      "https://ghproxy.net/https://github.com/lsdefine/GenericAgent/archive/refs/heads/main.tar.gz" \
      -o "${GA_CACHE}/main.tar.gz"
    tar -xzf "${GA_CACHE}/main.tar.gz" -C "${RUNTIME_ROOT}"
    mv "${RUNTIME_ROOT}/GenericAgent-main" "${GA_DIR}"
  fi
fi
if [[ ! -x "${RUNTIME_ROOT}/genericagent-env/bin/python" ]]; then
  "${PY312}" -m venv "${RUNTIME_ROOT}/genericagent-env"
fi
"${RUNTIME_ROOT}/genericagent-env/bin/pip" install -U pip wheel -i https://pypi.org/simple
if [[ -f "${RUNTIME_ROOT}/GenericAgent/requirements.txt" ]]; then
  "${RUNTIME_ROOT}/genericagent-env/bin/pip" install -r "${RUNTIME_ROOT}/GenericAgent/requirements.txt" -i https://pypi.org/simple
fi
"${RUNTIME_ROOT}/genericagent-env/bin/pip" install -e "${RUNTIME_ROOT}/GenericAgent" -i https://pypi.org/simple

log "ZeroClaw binary ..."
ZC_VER="v0.8.0"
ZC_TAR="zeroclaw-x86_64-unknown-linux-gnu.tar.gz"
ZC_URLS=(
  "https://ghproxy.net/https://github.com/zeroclaw-labs/zeroclaw/releases/download/${ZC_VER}/${ZC_TAR}"
  "https://github.com/zeroclaw-labs/zeroclaw/releases/download/${ZC_VER}/${ZC_TAR}"
)
ZC_TMP="${RUNTIME_ROOT}/.cache/zeroclaw"
mkdir -p "${ZC_TMP}"
if [[ ! -x "${RUNTIME_ROOT}/bin/zeroclaw" ]]; then
  downloaded=0
  for ZC_URL in "${ZC_URLS[@]}"; do
    if curl -fsSL --connect-timeout 30 --max-time 300 "${ZC_URL}" -o "${ZC_TMP}/${ZC_TAR}"; then
      downloaded=1
      break
    fi
  done
  if [[ "${downloaded}" -ne 1 ]]; then
    log "ERROR: failed to download ZeroClaw ${ZC_VER}"
    exit 1
  fi
  tar -xzf "${ZC_TMP}/${ZC_TAR}" -C "${ZC_TMP}"
  install -m 755 "${ZC_TMP}/zeroclaw" "${RUNTIME_ROOT}/bin/zeroclaw"
fi

log "Portable Node.js ${NODE_VER:-v22.19.0} (bind-mounted into SWE containers) ..."
NODE_VER="${NODE_VER:-v22.19.0}"
NODE_TAR="node-${NODE_VER}-linux-x64.tar.xz"
NODE_CACHE="${RUNTIME_ROOT}/.cache/node"
mkdir -p "${NODE_CACHE}"
if [[ ! -x "${RUNTIME_ROOT}/bin/node" ]]; then
  curl -fsSL --connect-timeout 30 --max-time 300 \
    "https://nodejs.org/dist/${NODE_VER}/${NODE_TAR}" -o "${NODE_CACHE}/${NODE_TAR}"
  tar -xJf "${NODE_CACHE}/${NODE_TAR}" -C "${NODE_CACHE}"
  install -m 755 "${NODE_CACHE}/node-${NODE_VER}-linux-x64/bin/node" "${RUNTIME_ROOT}/bin/node"
fi
NODE_BIN="${RUNTIME_ROOT}/bin/node"

log "OpenClaw (npm global into ${RUNTIME_ROOT}/npm) ..."
export npm_config_prefix="${RUNTIME_ROOT}/npm"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
if [[ ! -f "${RUNTIME_ROOT}/npm/lib/node_modules/openclaw/openclaw.mjs" ]]; then
  rm -rf "${RUNTIME_ROOT}/npm/lib/node_modules/openclaw"
  npm install -g openclaw@latest --prefix "${RUNTIME_ROOT}/npm" --registry https://registry.npmjs.org
fi

log "SWE-bench harness venv ..."
if [[ ! -x "${RUNTIME_ROOT}/swebench-env/bin/python" ]]; then
  "${PY312}" -m venv "${RUNTIME_ROOT}/swebench-env"
fi
SWE_PIP="${RUNTIME_ROOT}/swebench-env/bin/pip"
"${SWE_PIP}" install -U pip wheel -i https://pypi.org/simple
"${SWE_PIP}" install --only-binary=:all: 'pyarrow==17.0.0' -i https://pypi.org/simple
"${SWE_PIP}" install swebench --no-deps -i https://pypi.org/simple
"${SWE_PIP}" install beautifulsoup4 chardet docker ghapi GitPython python-dotenv requests rich tenacity tqdm unidiff -i https://pypi.org/simple
"${SWE_PIP}" install 'datasets>=2.14.0' --only-binary=:all: -i https://pypi.org/simple
"${SWE_PIP}" install modal pre-commit -i https://pypi.org/simple

log "Docker SWE image (${SMOKE_INSTANCE}) ..."
if ! docker image inspect "${LOCAL_IMAGE}" >/dev/null 2>&1; then
  docker pull "${EPOCH_IMAGE}"
  docker tag "${EPOCH_IMAGE}" "${LOCAL_IMAGE}"
fi

NODE_BIN="${RUNTIME_ROOT}/bin/node"

log "Writing ${CONFIG_ENV} ..."
cat >"${CONFIG_ENV}" <<EOF
# Claw-SWE-Bench environment (auto-generated)
CONDA_ENV_NAME=${CONDA_ENV_NAME}
VLLM_CONDA_ENV=${VLLM_CONDA_ENV}
CONDA_BASE=${CONDA_BASE}

MAFBENCH_ROOT=${MAFBENCH_ROOT}
CLAW_SWE_ROOT=${CLAW_SWE_ROOT}
CLAW_RUNTIME_ROOT=${RUNTIME_ROOT}

MODEL_PATH=/home/test/test12/models/Qwen3-4B-Thinking-2507
SERVED_MODEL_NAME=Qwen3-4B-Thinking-2507
VLLM_HOST=0.0.0.0

CLAW_PYTHON_HOME=${CLAW_PYTHON_HOME}
HERMES_ENV_PATH=${RUNTIME_ROOT}/hermes-env
NANOBOT_ENV_PATH=${RUNTIME_ROOT}/nanobot-env
GA_REPO_PATH=/opt/genericagent
GA_ENV_PATH=/opt/genericagent-env
GA_HOST_REPO_PATH=${RUNTIME_ROOT}/GenericAgent
GA_HOST_ENV_PATH=${RUNTIME_ROOT}/genericagent-env
ZEROCLAW_BIN=${RUNTIME_ROOT}/bin/zeroclaw
OPENCLAW_CLI_TIMEOUT=120

OPENCLAW_NODE_BIN=${NODE_BIN}
OPENCLAW_MODULE_DIR=${RUNTIME_ROOT}/npm/lib/node_modules/openclaw
OPENCLAW_STATE_DIR=${RUNTIME_ROOT}/openclaw-state

SWEBENCH_VENV=${RUNTIME_ROOT}/swebench-env
SWEBENCH_WORK_DIR=${RUNTIME_ROOT}/swebench-work

OPENAI_API_KEY=EMPTY
EOF

mkdir -p "${RUNTIME_ROOT}/openclaw-state/agents"
cat >"${RUNTIME_ROOT}/openclaw-state/openclaw.json" <<'EOF'
{
  "agents": { "list": [] },
  "models": {
    "providers": {
      "vllm-local": {
        "baseUrl": "http://host.docker.internal:8311/v1",
        "apiKey": "EMPTY",
        "api": "openai-completions",
        "models": [
          { "id": "Qwen3-4B-Thinking-2507", "name": "Qwen3-4B-Thinking-2507" }
        ]
      }
    }
  }
}
EOF

log "Verification ..."
export CLAW_PYTHON_HOME HERMES_ENV_PATH="${RUNTIME_ROOT}/hermes-env" \
  NANOBOT_ENV_PATH="${RUNTIME_ROOT}/nanobot-env" \
  GA_REPO_PATH="/opt/genericagent" GA_ENV_PATH="/opt/genericagent-env" \
  GA_HOST_REPO_PATH="${RUNTIME_ROOT}/GenericAgent" GA_HOST_ENV_PATH="${RUNTIME_ROOT}/genericagent-env" \
  ZEROCLAW_BIN="${RUNTIME_ROOT}/bin/zeroclaw" \
  OPENCLAW_NODE_BIN="${NODE_BIN}" OPENCLAW_MODULE_DIR="${RUNTIME_ROOT}/npm/lib/node_modules/openclaw" \
  OPENCLAW_STATE_DIR="${RUNTIME_ROOT}/openclaw-state" SWEBENCH_VENV="${RUNTIME_ROOT}/swebench-env" \
  SWEBENCH_WORK_DIR="${RUNTIME_ROOT}/swebench-work"

"${RUNTIME_ROOT}/bin/zeroclaw" --version 2>/dev/null \
  || docker run --rm -v "${RUNTIME_ROOT}/bin/zeroclaw:/usr/local/bin/zeroclaw:ro" \
       "${LOCAL_IMAGE}" zeroclaw --version
docker run --rm \
  -v "${RUNTIME_ROOT}/bin/node:/usr/bin/node:ro" \
  -v "${RUNTIME_ROOT}/npm/lib/node_modules/openclaw:/usr/lib/node_modules/openclaw:ro" \
  "${LOCAL_IMAGE}" node /usr/lib/node_modules/openclaw/openclaw.mjs --version
"${RUNTIME_ROOT}/hermes-env/bin/python" -c "import hermes_cli; print('hermes OK')"
"${RUNTIME_ROOT}/nanobot-env/bin/python" -c "import nanobot; print('nanobot OK')"
"${RUNTIME_ROOT}/swebench-env/bin/python" -c "import swebench; print('swebench OK')"
cd "${CLAW_SWE_ROOT}" && python -c "from claw_swebench.claws import CLAWS; print('claws', sorted(CLAWS))"
conda run -n "${VLLM_CONDA_ENV}" vllm --version
docker image inspect "${LOCAL_IMAGE}" --format 'docker {{.Id}}'

log "Done."
log "  Inference env: conda activate ${CONDA_ENV_NAME}"
log "  vLLM env:      conda activate ${VLLM_CONDA_ENV}"
log "  Smoke scripts: ${MAFBENCH_ROOT}/scripts/claw_swe_smoke/run_*_gpu*.sh"
