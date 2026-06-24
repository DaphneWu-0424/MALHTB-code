#!/usr/bin/env bash
# Clone official MARBLE repository (ulab-uiuc/MARBLE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

mkdir -p "${MAB_ROOT}/repos"
if [[ -d "${MARBLE_REPO}/.git" ]]; then
  echo "MARBLE repo already present at ${MARBLE_REPO}"
  exit 0
fi

echo "Cloning ulab-uiuc/MARBLE ..."
git clone --depth 1 https://github.com/ulab-uiuc/MARBLE.git "${MARBLE_REPO}"
echo "MARBLE cloned to ${MARBLE_REPO}"
