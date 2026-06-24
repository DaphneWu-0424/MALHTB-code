#!/usr/bin/env python3
"""Install MetaGPT config for local vLLM Qwen3-4B-Thinking-2507."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs" / "metagpt_qwen3_4b_thinking.yaml"
CONFIG_NAME = os.environ.get("METAGPT_CONFIG_NAME", "qwen3_4b_thinking.yaml")
CONFIG_ROOT = Path(os.environ.get("METAGPT_CONFIG_ROOT", Path.home() / ".metagpt"))

VLLM_PORT = os.environ.get("VLLM_PORT", "8340")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "Qwen3-4B-Thinking-2507")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")

def main() -> None:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("http://127.0.0.1:8340/v1", f"http://127.0.0.1:{VLLM_PORT}/v1")
    text = text.replace("Qwen3-4B-Thinking-2507", SERVED_MODEL_NAME)
    text = text.replace('api_key: "EMPTY"', f'api_key: "{OPENAI_API_KEY}"')
    dest = CONFIG_ROOT / CONFIG_NAME
    dest.write_text(text, encoding="utf-8")
    # Official default config2.yaml for MetaGPT tools that still read it
    shutil.copy2(dest, CONFIG_ROOT / "config2.yaml")
    print(f"Installed MetaGPT config: {dest}")


if __name__ == "__main__":
    main()
