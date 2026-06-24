#!/usr/bin/env bash
# Dispatch official Toolathlon evaluation (public service or local docker).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

case "${TOOLATHLON_EVAL_MODE}" in
  public)
    bash "${SCRIPT_DIR}/run_public_eval.sh"
    ;;
  local)
    bash "${SCRIPT_DIR}/run_local_eval.sh"
    ;;
  *)
    echo "Unknown TOOLATHLON_EVAL_MODE=${TOOLATHLON_EVAL_MODE} (use public or local)"
    exit 1
    ;;
esac
