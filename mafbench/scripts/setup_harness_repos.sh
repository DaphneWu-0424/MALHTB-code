#!/usr/bin/env bash
# Clone official agent harness / benchmark repositories into mafbench/repos/.
set -euo pipefail

MAFBENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"
REPOS_DIR="${MAFBENCH_ROOT}/repos"

declare -A HARNESS_REPOS=(
  [claw-eval]="https://github.com/claw-eval/claw-eval.git"
  [claw-swe-bench]="https://github.com/opensquilla/claw-swe-bench.git"
  [WildClawBench]="https://github.com/InternLM/WildClawBench.git"
  [everything-claude-code]="https://github.com/affaan-m/everything-claude-code.git"
  [harness-bench]="https://github.com/Qihoo360/harness-bench.git"
  [hal-harness]="https://github.com/princeton-pli/hal-harness.git"
)

mkdir -p "${REPOS_DIR}"

for name in "${!HARNESS_REPOS[@]}"; do
  url="${HARNESS_REPOS[$name]}"
  target="${REPOS_DIR}/${name}"
  if [[ -d "${target}/.git" ]]; then
    echo "[skip] ${name} already present at ${target}"
    continue
  fi
  echo "[clone] ${name} <- ${url}"
  git clone --depth 1 "${url}" "${target}"
done

echo "Harness repos ready under ${REPOS_DIR}:"
ls -1 "${REPOS_DIR}"
