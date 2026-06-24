"""Strip Thinking-model tags from LLM output (shared by harness subprocess bridges)."""

from __future__ import annotations

import re

_THINK_OPEN = chr(60) + "think" + chr(62)
_THINK_CLOSE = chr(60) + "/" + "think" + chr(62)
_THINKING_BLOCK_RE = re.compile(
    re.escape(_THINK_OPEN) + r"[\s\S]*?" + re.escape(_THINK_CLOSE),
    re.IGNORECASE,
)


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    return _THINKING_BLOCK_RE.sub("", str(text)).strip()
