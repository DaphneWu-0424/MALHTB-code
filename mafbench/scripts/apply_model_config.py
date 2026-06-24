#!/usr/bin/env python3
"""
Apply local vLLM model configuration to upstream MAFBench files.

Reads settings from environment (sourced by scripts/lib/common.sh) and patches
hard-coded model names / API endpoints so all benchmark modules route to the
local Qwen3-4B-Thinking vLLM server.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

MAFBENCH_ROOT = Path(__file__).resolve().parents[1]
REPO = MAFBENCH_ROOT / "repos" / "MAFBench"

MODEL = os.environ.get("SERVED_MODEL_NAME", "Qwen3-4B-Thinking-2507")
API_BASE = os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8320/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")
MEMORY_DIR = os.environ.get(
    "CREWAI_MEMORY_DIR", str(MAFBENCH_ROOT / ".cache" / "crewai_memory")
)
TOOLBENCH_PORT = os.environ.get("TOOLBENCH_PORT", "8080")


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    print(f"  patched {path.relative_to(MAFBENCH_ROOT)}")


def patch_env_file() -> None:
    env_path = REPO / ".env"
    lines = [
        f"OPENAI_API_KEY={API_KEY}",
        f"OPENAI_API_BASE={API_BASE}",
        f"OPENAI_BASE_URL={API_BASE}",
    ]
    _write(env_path, "\n".join(lines) + "\n")


def patch_reasoning_config() -> None:
    path = REPO / "single_agent" / "reasoning" / "config.py"
    text = path.read_text(encoding="utf-8")
    for key in ("llm", "planning_llm", "math_judge_llm"):
        text = re.sub(
            rf'^(\s*"{key}":\s*)"[^"]*"',
            rf'\1"{MODEL}"',
            text,
            count=1,
            flags=re.MULTILINE,
        )
    _write(path, text)


def patch_memory_config() -> None:
    path = REPO / "single_agent" / "memory" / "config.py"
    text = path.read_text(encoding="utf-8")
    replacements = {
        r'openai_sdk_llm_model = "[^"]*"': f'openai_sdk_llm_model = "openai/{MODEL}"',
        r'agno_llm_model = "[^"]*"': f'agno_llm_model = "{MODEL}"',
        r'crewai_llm_model = "[^"]*"': f'crewai_llm_model = "openai/{MODEL}"',
        r'langgraph_llm_model = "[^"]*"': f'langgraph_llm_model = "{MODEL}"',
        r'autogen_llm_model = "[^"]*"': f'autogen_llm_model = "{MODEL}"',
        r'eval_llm_model = "[^"]*"': f'eval_llm_model = "{MODEL}"',
        r'storage_directory = "[^"]*"': f'storage_directory = "{MEMORY_DIR}"',
    }
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text, count=1)
    _write(path, text)


def patch_framework_overhead() -> None:
    path = REPO / "single_agent" / "framework_overhead" / "run_overhead.py"
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r'^MODEL = .*$',
        f'MODEL = "openai/{MODEL}"',
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r'^MODEL_NO_Prefix = .*$',
        f'MODEL_NO_Prefix = "{MODEL}"',
        text,
        flags=re.MULTILINE,
    )
    _write(path, text)


def patch_topology() -> None:
    path = REPO / "multi_agent" / "topology" / "run_all_experiments.py"
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r'^MODEL = .*$',
        f'MODEL = "{MODEL}"',
        text,
        flags=re.MULTILINE,
    )
    _write(path, text)


def patch_topology_model_providers() -> None:
    path = REPO / "multi_agent" / "topology" / "model_providers.py"
    text = path.read_text(encoding="utf-8")
    entry = f'    "{MODEL}": "openai",'
    if f'"{MODEL}"' not in text:
        inserted = False
        for anchor in (
            '    "o4-mini": "openai",\n',
            '    # ---- OpenAI ----\n',
            "MODEL_PROVIDER = {\n",
        ):
            if anchor in text:
                text = text.replace(anchor, anchor + (entry + "\n" if anchor.endswith("{\n") else entry + "\n"), 1)
                inserted = True
                break
        if not inserted:
            raise SystemExit(f"Cannot patch MODEL_PROVIDER in {path}")
    _write(path, text)


def patch_topology_rate_limiter() -> None:
    path = REPO / "multi_agent" / "agentsNetOriginalCode" / "LiteralMessagePassing.py"
    text = path.read_text(encoding="utf-8")
    entry = (
        f'    "{MODEL}": dict(\n'
        f"        requests_per_second=10,\n"
        f"        check_every_n_seconds=0.1,\n"
        f"        max_bucket_size=200,\n"
        f"    ),"
    )
    if f'"{MODEL}"' not in text:
        text = text.replace(
            "RATE_LIMITER_KWARGS = {\n",
            f"RATE_LIMITER_KWARGS = {{\n{entry}\n",
            1,
        )
    _write(path, text)


def patch_tool_use_run_all() -> None:
    path = REPO / "single_agent" / "tool_use" / "run_all.py"
    text = path.read_text(encoding="utf-8")
    text = text.replace("'model': 'gpt-4o-mini'", f"'model': '{MODEL}'")
    text = text.replace('TOOL_SELECTOR_MODEL = "gpt-4o-mini"', f'TOOL_SELECTOR_MODEL = "{MODEL}"')
    text = text.replace('EVALUATOR_MODEL = "gpt-4o-mini"', f'EVALUATOR_MODEL = "{MODEL}"')
    text = text.replace(
        'SERVER_URL = "http://localhost:8080/virtual"',
        f'SERVER_URL = "http://127.0.0.1:{TOOLBENCH_PORT}/virtual"',
    )
    _write(path, text)


def patch_toolbench_server_config() -> None:
    path = REPO / "single_agent" / "tool_use" / "StableToolBench" / "server" / "config.yml"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^api_base:.*$", f"api_base: {API_BASE}", text, flags=re.MULTILINE)
    text = re.sub(r"^model:.*$", f"model: {MODEL}", text, flags=re.MULTILINE)
    text = re.sub(r"^port:.*$", f"port: {TOOLBENCH_PORT}", text, flags=re.MULTILINE)
    _write(path, text)


def patch_direct_llm_planning() -> None:
    path = REPO / "single_agent" / "reasoning" / "direct_llm_planning_test.py"
    text = path.read_text(encoding="utf-8")

    client_block = (
        f'\nclient = OpenAI(\n'
        f'    api_key=os.getenv("OPENAI_API_KEY", "{API_KEY}"),\n'
        f'    base_url=os.getenv("OPENAI_API_BASE", "{API_BASE}"),\n'
        f')\n'
    )
    if re.search(r"^client = OpenAI\(", text, flags=re.MULTILINE) is None:
        text = text.replace("load_dotenv()\n", "load_dotenv()" + client_block, 1)

    text = re.sub(
        r'MODEL_CONFIGS = \[.*?\]',
        f'''MODEL_CONFIGS = [
    {{
        "llm": "{MODEL}",
        "planning_llm": "{MODEL}",
        "math_judge_llm": "{MODEL}",
    }},
]''',
        text,
        count=1,
        flags=re.DOTALL,
    )
    _write(path, text)


def patch_agno_memory_base_url() -> None:
    path = REPO / "single_agent" / "memory" / "agno_test.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r'base_url="http://localhost:5001/v1"',
        f'base_url="{API_BASE}"',
        text,
    )
    _write(path, text)


def main() -> None:
    if not REPO.is_dir():
        raise SystemExit(f"MAFBench repo not found: {REPO}")

    print(f"Applying model config: {MODEL} @ {API_BASE}")
    patch_env_file()
    patch_reasoning_config()
    patch_memory_config()
    patch_framework_overhead()
    patch_topology()
    patch_topology_model_providers()
    patch_topology_rate_limiter()
    patch_tool_use_run_all()
    patch_toolbench_server_config()
    patch_direct_llm_planning()
    patch_agno_memory_base_url()
    print("Model configuration applied.")


if __name__ == "__main__":
    main()
