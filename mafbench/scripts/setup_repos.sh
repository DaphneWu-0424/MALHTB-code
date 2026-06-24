#!/usr/bin/env bash
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPO_DIR="${MAFBENCH_ROOT}/repos/MAFBench"

if [[ -d "${REPO_DIR}/.git" ]]; then
  echo "MAFBench repo already present at ${REPO_DIR}"
else
  mkdir -p "${MAFBENCH_ROOT}/repos"
  git clone --depth 1 https://github.com/CoDS-GCS/MAFBench.git "${REPO_DIR}"
  echo "Cloned MAFBench to ${REPO_DIR}"
fi

bash "${MAFBENCH_ROOT}/scripts/setup_harness_repos.sh"
