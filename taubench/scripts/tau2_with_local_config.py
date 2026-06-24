#!/usr/bin/env python3
"""Patch tau2 evaluator LLM defaults to local vLLM, then run tau2 CLI."""

import importlib
import json
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from malhtb_tau2_patches import apply_nl_assertions_patch, apply_quiet_patches


def _eval_llm() -> str:
    return os.environ.get(
        "MALHTB_EVAL_LLM",
        os.environ.get("AGENT_LLM", "openai/Qwen3-4B-Thinking-2507"),
    )


def _eval_llm_args() -> dict:
    raw = os.environ.get(
        "MALHTB_EVAL_LLM_ARGS",
        os.environ.get("AGENT_LLM_ARGS", "{}"),
    )
    return json.loads(raw)


def apply_local_llm_patch() -> None:
    apply_quiet_patches()

    llm = _eval_llm()
    args = _eval_llm_args()

    import tau2.config as cfg

    cfg.DEFAULT_LLM_NL_ASSERTIONS = llm
    cfg.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(args)
    cfg.DEFAULT_LLM_ENV_INTERFACE = llm
    cfg.DEFAULT_LLM_ENV_INTERFACE_ARGS = dict(args)
    cfg.DEFAULT_LLM_AGENT = llm
    cfg.DEFAULT_LLM_USER = llm

    for mod_name, attrs in (
        (
            "tau2.evaluator.evaluator_nl_assertions",
            ["DEFAULT_LLM_NL_ASSERTIONS", "DEFAULT_LLM_NL_ASSERTIONS_ARGS"],
        ),
        (
            "tau2.environment.utils.interface_agent",
            ["DEFAULT_LLM_ENV_INTERFACE", "DEFAULT_LLM_ENV_INTERFACE_ARGS"],
        ),
    ):
        mod = importlib.import_module(mod_name)
        for attr in attrs:
            setattr(mod, attr, dict(args) if attr.endswith("_ARGS") else llm)

    apply_nl_assertions_patch()


def main() -> None:
    apply_local_llm_patch()
    from tau2.cli import main as tau2_main

    sys.argv = ["tau2"] + sys.argv[1:]
    tau2_main()


if __name__ == "__main__":
    main()
