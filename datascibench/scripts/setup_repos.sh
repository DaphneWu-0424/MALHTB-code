#!/usr/bin/env bash
# Clone official DataSciBench repository (includes MetaGPT submodule content).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

mkdir -p "$(dirname "${REPO_DIR}")"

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

clone_or_update "https://github.com/THUDM/DataSciBench.git" "${REPO_DIR}"
echo "DataSciBench repository ready at ${REPO_DIR}"
