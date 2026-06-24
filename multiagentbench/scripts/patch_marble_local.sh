#!/usr/bin/env bash
# Apply minimal local patches to upstream MARBLE for this machine.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

require_marble_repo

DB_ENV="${MARBLE_DIR}/environments/db_env.py"
ANOMALY_PY="${MARBLE_DIR}/environments/db_env_docker/anomaly_trigger/anomaly.py"

if grep -q 'sudo docker' "${DB_ENV}"; then
  sed -i 's/\["sudo", "docker"/["docker"/g' "${DB_ENV}"
  sed -i 's/sudo docker /docker /g' "${DB_ENV}"
  echo "Patched ${DB_ENV}: use docker without sudo"
fi

if [[ -f "${ANOMALY_PY}" ]] && grep -q 'sudo docker' "${ANOMALY_PY}"; then
  sed -i 's/sudo docker/docker/g' "${ANOMALY_PY}"
  echo "Patched ${ANOMALY_PY}"
fi

EVALUATOR_PY="${MARBLE_DIR}/evaluator/evaluator.py"
if [[ -f "${EVALUATOR_PY}" ]] && ! python -m py_compile "${EVALUATOR_PY}" 2>/dev/null; then
  python - "${EVALUATOR_PY}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = """            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                ratings = json.loads(json_str)
                # Ensure ratings are integers
                ratings_dict: Dict[str, int] = {k: int(v) for k, v in ratings.items()}
                return ratings_dict
            except json.JSONDecodeError:
                self.logger.error("Failed to parse JSON from assistant's answer.")
                return {}
        else:
            self.logger.error("No JSON found in assistant's answer.")
            return {}"""
new = """            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                ratings = json.loads(json_str)
                # Ensure ratings are integers
                ratings_dict: Dict[str, int] = {k: int(v) for k, v in ratings.items()}
                return ratings_dict
            self.logger.error("No JSON found in assistant's answer.")
            return {}
        except json.JSONDecodeError:
            self.logger.error("Failed to parse JSON from assistant's answer.")
            return {}"""
if old in text:
    path.write_text(text.replace(old, new))
    print(f"Patched {path}: fixed parse_research_ratings try/except")
PY
fi

EVALUATOR_PY="${MARBLE_DIR}/evaluator/evaluator.py"
if [[ -f "${EVALUATOR_PY}" ]] && grep -q "evaluator/evaluator_prompts.json" "${EVALUATOR_PY}"; then
  python - "${EVALUATOR_PY}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = "        with open('evaluator/evaluator_prompts.json', 'r', encoding='utf-8') as f:\n            self.evaluation_prompts = json.load(f)"
new = "        prompts_path = os.path.join(os.path.dirname(__file__), 'evaluator_prompts.json')\n        with open(prompts_path, 'r', encoding='utf-8') as f:\n            self.evaluation_prompts = json.load(f)"
if old in text:
    path.write_text(text.replace(old, new))
    print(f"Patched {path}: use __file__-relative evaluator_prompts.json")
PY
fi

MILESTONE_PY="${MARBLE_DIR}/utils/milestone.py"
if [[ -f "${MILESTONE_PY}" ]] && grep -q 'marble/utils/milestone_prompt.yaml' "${MILESTONE_PY}"; then
  python - "${MILESTONE_PY}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
if 'import os' not in text.split('\n', 5)[0:5]:
    text = text.replace('import time\n\nimport yaml', 'import os\nimport time\n\nimport yaml', 1)
text = text.replace(
    'with open("marble/utils/milestone_prompt.yaml", "r") as file:',
    'prompt_path = os.path.join(os.path.dirname(__file__), "milestone_prompt.yaml")\n        with open(prompt_path, "r") as file:',
)
path.write_text(text)
print(f"Patched {path}: use __file__-relative milestone_prompt.yaml")
PY
fi

ERROR_HANDLER_PY="${MARBLE_DIR}/llms/error_handler.py"
if [[ -f "${ERROR_HANDLER_PY}" ]] && grep -q 'return None' "${ERROR_HANDLER_PY}"; then
  python - "${ERROR_HANDLER_PY}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = """            attempts = 0
            while attempts < modified_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    wait_time = modified_base_wait_time * (2**attempts)
                    print(f"Attempt {attempts + 1} failed: {e}")
                    print(f"Waiting {wait_time} seconds before retrying...")
                    time.sleep(wait_time)
                    attempts += 1
            print(
                f"Failed to execute '{func.__name__}' after {modified_retries} retries."
            )
            return None"""
new = """            attempts = 0
            last_error: Optional[BaseException] = None
            while attempts < modified_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    wait_time = modified_base_wait_time * (2**attempts)
                    print(f"Attempt {attempts + 1} failed: {e}")
                    print(f"Waiting {wait_time} seconds before retrying...")
                    time.sleep(wait_time)
                    attempts += 1
            print(
                f"Failed to execute '{func.__name__}' after {modified_retries} retries."
            )
            if last_error is not None:
                raise RuntimeError(
                    f"Failed to execute '{func.__name__}' after {modified_retries} retries."
                ) from last_error
            raise RuntimeError(
                f"Failed to execute '{func.__name__}' after {modified_retries} retries."
            )"""
if old in text:
    path.write_text(text.replace(old, new))
    print(f"Patched {path}: raise after retry exhaustion")
PY
fi

echo "MARBLE local patches applied."
