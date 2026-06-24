"""Runtime patches for tau2 + local vLLM (Thinking models, log noise)."""

import json
import logging
import re
from typing import Any

# Qwen3 Thinking: <think>...</think> (built via chr to avoid editor/XML mangling)
_THINK_OPEN = chr(60) + "think" + chr(62)
_THINK_CLOSE = chr(60) + "/" + "think" + chr(62)
_THINKING_BLOCK_RE = re.compile(
    re.escape(_THINK_OPEN) + r"[\s\S]*?" + re.escape(_THINK_CLOSE),
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from Thinking-model output (thinking tags / markdown fences)."""
    if not text or not str(text).strip():
        raise json.JSONDecodeError("empty model response", text or "", 0)

    cleaned = _THINKING_BLOCK_RE.sub("", str(text)).strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise json.JSONDecodeError("no JSON object in model response", cleaned, 0)

    return json.loads(cleaned[start : end + 1])


def _patch_quiet_logging() -> None:
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    import tau2.utils.llm_utils as llm_utils

    def _quiet_get_response_cost(response) -> float:
        try:
            response.model = llm_utils._parse_ft_model_name(response.model)
            return llm_utils.completion_cost(completion_response=response)
        except Exception:
            return 0.0

    llm_utils.get_response_cost = _quiet_get_response_cost

    import tau2.utils.utils as tau2_utils

    def _quiet_get_commit_hash() -> str:
        return "unknown"

    tau2_utils.get_commit_hash = _quiet_get_commit_hash


def _patch_nl_assertions_json() -> None:
    from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
    from tau2.data_model.message import SystemMessage, UserMessage
    from tau2.data_model.simulation import NLAssertionCheck
    from tau2.evaluator.evaluator_nl_assertions import NLAssertionsEvaluator
    from tau2.utils.llm_utils import generate

    nl_system_suffix = (
        "\nIMPORTANT: Respond with ONLY a single valid JSON object. "
        "Do not use markdown, code fences, or thinking tags. "
        "The first character of your reply must be `{` and the last must be `}`."
    )

    @classmethod
    def _malhtb_evaluate_nl_assertions(cls, trajectory, nl_assertions):
        trajectory_str = "\n".join(
            [f"{message.role}: {message.content}" for message in trajectory]
        )
        system_prompt = """
        TASK
        - You will be given a list of expected outcomes and a conversation that was collected during a test case run.
        - The conversation is between an agent and a customer.
        - Your job is to evaluate whether the agent satisfies each of the expected outcomes.
        - Grade each expected outcome individually.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your classification
        - `metExpectation`: `true` if the agent satisfies the expected outcomes, `false` otherwise
        - `expectedOutcome`: repeat the expectation from the input that you are grading

        Example response structure:
        {
            "results": [
                {
                    "expectedOutcome": "<one of the expected outcomes from the input>",
                    "reasoning": "<reasoning trace>",
                    "metExpectation": <false or true>,
                }
            ]
        }
        """ + nl_system_suffix

        user_prompt = f"""
        conversation:
        {trajectory_str}

        expectedOutcomes:
        {nl_assertions}
        """

        messages = [
            SystemMessage(role="system", content=system_prompt),
            UserMessage(role="user", content=user_prompt),
        ]

        nl_args = dict(DEFAULT_LLM_NL_ASSERTIONS_ARGS)
        nl_args.setdefault("temperature", 0.0)
        nl_args.setdefault("max_tokens", 2048)

        assistant_message = generate(
            model=DEFAULT_LLM_NL_ASSERTIONS,
            messages=messages,
            call_name="nl_assertions_eval",
            **nl_args,
        )
        result_data = extract_json_object(assistant_message.content)
        return [
            NLAssertionCheck(
                nl_assertion=result["expectedOutcome"],
                met=result["metExpectation"],
                justification=result["reasoning"],
            )
            for result in result_data.get("results", [])
        ]

    NLAssertionsEvaluator.evaluate_nl_assertions = _malhtb_evaluate_nl_assertions


def apply_quiet_patches() -> None:
    _patch_quiet_logging()


def apply_nl_assertions_patch() -> None:
    _patch_nl_assertions_json()


def apply_malhtb_patches() -> None:
    apply_quiet_patches()
    apply_nl_assertions_patch()
