#!/usr/bin/env bash
# Official DataSciBench evaluation: python -m experiments.evaluate
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

RUN_TAG="${RUN_TAG:-}"
if [[ -z "${RUN_TAG}" && -f "${RESULTS_DIR}/.latest_run_tag" ]]; then
  RUN_TAG="$(cat "${RESULTS_DIR}/.latest_run_tag")"
fi

EVAL_LOG="${LOG_DIR}/evaluate_${RUN_TAG:-manual}_$(date +%Y%m%d_%H%M%S).log"
OUT_DIR="${RESULTS_DIR}/${RUN_TAG:-evaluate_only}"
mkdir -p "${OUT_DIR}"

echo "========== DataSciBench official evaluate (TFC framework) =========="
run_in_repo python -m experiments.evaluate \
  --task_id all \
  --model_id "${DATASCIBENCH_MODEL_ID}" \
  2>&1 | tee "${EVAL_LOG}"

# Official BigCodeBench function eval (bcb tasks)
if compgen -G "${REPO_DIR}/data/bcb*" > /dev/null; then
  echo "========== DataSciBench evaluate_tmc (BigCodeBench functions) =========="
  run_in_repo python -m experiments.evaluate_tmc \
    --model_id "${DATASCIBENCH_MODEL_ID}" \
    2>&1 | tee -a "${EVAL_LOG}"
fi

if [[ -f "${REPO_DIR}/evaluation_results/${DATASCIBENCH_MODEL_ID}_results.csv" ]]; then
  cp "${REPO_DIR}/evaluation_results/${DATASCIBENCH_MODEL_ID}_results.csv" "${OUT_DIR}/results.csv"
fi

python3 - <<'PY' "${OUT_DIR}/summary.json" "${REPO_DIR}" "${DATASCIBENCH_MODEL_ID}"
import csv
import json
import sys
from pathlib import Path

out, repo, model_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
csv_path = repo / "evaluation_results" / f"{model_id}_results.csv"
summary = {"model_id": model_id, "csv": str(csv_path), "metrics": {}}
if csv_path.is_file():
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    crs = [float(r["result_cr"]) for r in rows if r.get("result_cr") not in ("", None)]
    if crs:
        summary["metrics"]["mean_result_cr"] = sum(crs) / len(crs)
        summary["metrics"]["num_cases"] = len(crs)
out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("Summary:", out)
PY

echo "Evaluation complete: ${OUT_DIR}"
