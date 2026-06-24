#!/usr/bin/env bash
# Download official ground-truth data from HuggingFace (zd21/DataSciBench).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_conda_env
require_repo
activate_conda_env

GT_MARKER="${REPO_DIR}/data/.gt_downloaded"
if [[ -f "${GT_MARKER}" ]]; then
  echo "Ground truth already downloaded (${GT_MARKER})"
  exit 0
fi

echo "Downloading official DataSciBench ground truth from HuggingFace ..."
pip install -q "huggingface_hub[cli]"

python3 - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import os

repo = Path(os.environ["REPO_DIR"])
repo.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="zd21/DataSciBench",
    repo_type="dataset",
    local_dir=str(repo / "hf_data"),
)
print("Downloaded to", repo / "hf_data")
PY

# Official README: move gt to data/task_id/gt
python3 - <<'PY'
import os
import shutil
from pathlib import Path

repo = Path(os.environ["REPO_DIR"])
hf = repo / "hf_data"
data = repo / "data"
if not hf.exists():
    raise SystemExit("hf_data missing after download")

for task_dir in data.iterdir() if data.exists() else []:
    if not task_dir.is_dir():
        continue
    src_candidates = [
        hf / task_dir.name / "gt",
        hf / "data" / task_dir.name / "gt",
        hf / task_dir.name,
    ]
    for src in src_candidates:
        if src.exists() and src.is_dir():
            dest = task_dir / "gt"
            if dest.exists():
                break
            shutil.copytree(src, dest)
            print(f"Installed GT for {task_dir.name}")
            break

marker = data / ".gt_downloaded"
marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text("ok\n", encoding="utf-8")
PY

echo "Ground truth installation complete."
