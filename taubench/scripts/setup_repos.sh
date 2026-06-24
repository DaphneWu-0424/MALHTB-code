#!/usr/bin/env bash
# Clone official τ-bench repositories (τ¹ original + τ²/τ³ unified repo).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

mkdir -p "${REPOS_DIR}"

clone_or_update() {
  local url="$1"
  local dest="$2"
  if [[ -d "${dest}/.git" ]]; then
    echo "Updating $(basename "${dest}") ..."
    git -C "${dest}" pull --ff-only || true
    return
  fi
  echo "Cloning $(basename "${dest}") ..."
  if git clone --depth 1 "${url}" "${dest}"; then
    return
  fi
  local repo_path="${url#https://github.com/}"
  repo_path="${repo_path%.git}"
  git clone --depth 1 "git@github.com:${repo_path}.git" "${dest}"
}

if [[ ! -d "${TAU1_REPO}/tau_bench" ]]; then
  clone_or_update "https://github.com/sierra-research/tau-bench.git" "${TAU1_REPO}"
fi

if [[ ! -d "${TAU2_REPO}/src/tau2" ]]; then
  clone_or_update "https://github.com/sierra-research/tau2-bench.git" "${TAU2_REPO}"
fi

echo "Repositories ready under ${REPOS_DIR}"
