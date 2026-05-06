"""DIAL Azure OpenAI wrapper.

This module intentionally differs in API and naming from the earlier `ai_agent`
wrapper, while providing the same capability: OpenAI-format tool calling.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AzureOpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessage

from .env import api_key, dial_endpoint, model_api_version

logger = logging.getLogger(__name__)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", None)
        return code is not None and int(code) >= 500
    return False


class DialToolChat:
    """Chat completions client with optional tool definitions."""

    def __init__(
        self,
        *,
        deployment: str,
        max_retries: int = 5,
        initial_backoff_s: float = 1.0,
    ) -> None:
        self.deployment = deployment
        self.max_retries = max_retries
        self.initial_backoff_s = initial_backoff_s
        self._client = AzureOpenAI(
            api_key=api_key(),
            azure_endpoint=dial_endpoint(),
            api_version=model_api_version(),
        )

    def create(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = 800,
        tool_choice: str | None = "auto",
    ) -> ChatCompletionMessage:
        if self.max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        backoff = self.initial_backoff_s
        for attempt in range(self.max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.deployment,
                    "messages": messages,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                if tools:
                    kwargs["tools"] = tools
                    if tool_choice is not None:
                        kwargs["tool_choice"] = tool_choice
                resp = self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message
            except BaseException as exc:
                if not _retryable(exc) or attempt == self.max_retries - 1:
                    raise
                logger.warning(
                    "Transient DIAL error (%d/%d): %s; backing off %.1fs",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 60.0)

        raise RuntimeError("unreachable")

    def simple_text(self, *, system: str, user: str) -> str:
        msg = self.create(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            tools=None,
            temperature=0.0,
            max_tokens=250,
            tool_choice=None,
        )
        return msg.content or ""

