"""Unified OpenAI-compatible model client for all harness adapters."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from malhtb_core.logger import TraceLogger

MALHTB_MODEL_NAME_ENV = "MALHTB_MODEL_NAME"
MALHTB_API_BASE_ENV = "MALHTB_API_BASE"
MALHTB_API_KEY_ENV = "MALHTB_API_KEY"


@dataclass
class ModelConfig:
    model_name: str
    api_base: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelCallResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    usage_source: str
    model: str


def estimate_tokens(text: str) -> int:
    """Fallback token estimator when backend usage is unavailable."""
    if not text:
        return 0
    return max(1, len(text.split()))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    parts: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return estimate_tokens("\n".join(parts))


class ModelClient:
    """Shared OpenAI-compatible client; all model calls are traced via TraceLogger."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._client = None

    @classmethod
    def from_env_and_config(cls, data: dict[str, Any]) -> ModelClient:
        model_name = os.getenv(MALHTB_MODEL_NAME_ENV, data.get("model_name", data.get("model", "")))
        api_base = os.getenv(MALHTB_API_BASE_ENV, data.get("api_base", ""))
        api_key = os.getenv(MALHTB_API_KEY_ENV, data.get("api_key", "EMPTY"))
        return cls(
            ModelConfig(
                model_name=str(model_name),
                api_base=str(api_base),
                api_key=str(api_key or "EMPTY"),
                temperature=float(data.get("temperature", 0.0)),
                top_p=float(data.get("top_p", 1.0)),
                max_tokens=int(data.get("max_tokens", 4096)),
                extra=dict(data.get("extra") or {}),
            )
        )

    @classmethod
    def from_yaml_dict(cls, data: dict[str, Any]) -> ModelClient:
        return cls.from_env_and_config(data)

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "openai package is required for ModelClient; install with: pip install openai"
                ) from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.api_base,
            )
        return self._client

    def is_configured(self) -> bool:
        return bool(self.config.model_name and self.config.api_base)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        agent: str,
        logger: TraceLogger,
        enabled: bool = True,
        scaffold_content: str | None = None,
        **overrides: Any,
    ) -> ModelCallResult:
        """Execute one model call, log model_call trace event, and return usage metrics."""
        if enabled and self.is_configured():
            result = self._complete_remote(messages, overrides=overrides)
        else:
            content = scaffold_content or self._default_scaffold_content(agent, messages)
            prompt_tokens = estimate_messages_tokens(messages)
            completion_tokens = estimate_tokens(content)
            result = ModelCallResult(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_sec=0.0,
                usage_source="estimated",
                model=self.config.model_name,
            )

        logger.log_model_call(
            agent=agent,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_sec=result.latency_sec,
            model=result.model,
            usage_source=result.usage_source,
        )
        return result

    def _complete_remote(
        self,
        messages: list[dict[str, Any]],
        *,
        overrides: dict[str, Any],
    ) -> ModelCallResult:
        client = self._ensure_client()
        started = time.perf_counter()
        response = client.chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            temperature=float(overrides.get("temperature", self.config.temperature)),
            top_p=float(overrides.get("top_p", self.config.top_p)),
            max_tokens=int(overrides.get("max_tokens", self.config.max_tokens)),
        )
        latency_sec = round(time.perf_counter() - started, 4)
        content = response.choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
            prompt_tokens = int(usage.prompt_tokens)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            usage_source = "api"
        else:
            prompt_tokens = estimate_messages_tokens(messages)
            completion_tokens = estimate_tokens(content)
            usage_source = "estimated"

        return ModelCallResult(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_sec=latency_sec,
            usage_source=usage_source,
            model=self.config.model_name,
        )

    @staticmethod
    def _default_scaffold_content(agent: str, messages: list[dict[str, Any]]) -> str:
        user_parts = [
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "user"
        ]
        preview = user_parts[-1][:80] if user_parts else "task"
        return f"[scaffold] agent={agent} acknowledged: {preview}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        agent: str,
        logger: TraceLogger,
        enabled: bool = True,
        **kwargs: Any,
    ) -> ModelCallResult:
        """Backward-compatible alias for complete()."""
        return self.complete(
            messages,
            agent=agent,
            logger=logger,
            enabled=enabled,
            **kwargs,
        )


def create_model_client(model_config: dict[str, Any]) -> ModelClient:
    """Factory used by all harness adapters."""
    return ModelClient.from_env_and_config(model_config)
