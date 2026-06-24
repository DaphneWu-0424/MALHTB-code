#!/usr/bin/env bash
# Clone official Toolathlon repository.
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
  local attempt
  for attempt in 1 2 3; do
    if git clone --depth 1 "${url}" "${dest}"; then
      return
    fi
    echo "Clone attempt ${attempt} failed; retrying in 5s ..."
    rm -rf "${dest}"
    sleep 5
  done
  local repo_path="${url#https://github.com/}"
  repo_path="${repo_path%.git}"
  git clone --depth 1 "git@github.com:${repo_path}.git" "${dest}"
}

clone_or_update "https://github.com/hkust-nlp/Toolathlon.git" "${REPO_DIR}"
echo "Toolathlon repository ready at ${REPO_DIR}"
