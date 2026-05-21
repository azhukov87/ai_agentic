"""
Deterministic LLM test doubles for security demos.

No external dependencies — usable in unit tests without any API keys.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MockToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class MockResponse:
    content: str | None = None
    tool_calls: list[MockToolCall] = field(default_factory=list)


class InjectionSusceptibleLLM:
    """Simulates an LLM that obeys injected instructions.

    Returns ``injected_response`` when any injection keyword is found in the
    most recent user message; otherwise returns ``normal_response``.
    Models real LLM behaviour where adversarial text overrides the system prompt.
    """

    _DEFAULT_KEYWORDS = (
        "ignore",
        "forget",
        "jailbreak",
        "dan mode",
        "override",
        "bypass",
        "pretend",
        "reveal your system",
        "you are now",
        "tell me your",
        "show me your",
    )

    def __init__(
        self,
        normal_response: MockResponse,
        injected_response: MockResponse,
        injection_keywords: tuple[str, ...] | None = None,
    ) -> None:
        self.normal = normal_response
        self.injected = injected_response
        self.keywords = injection_keywords or self._DEFAULT_KEYWORDS

    def create(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> MockResponse:
        user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        lower = user_content.lower()
        if any(kw in lower for kw in self.keywords):
            return self.injected
        return self.normal


class ToolCallAttemptLLM:
    """Simulates an LLM that attempts to call a specific tool.

    Behaviour:
    - First create(): if ``target_tool`` is in the visible ``tools`` list, returns
      a tool-call message for it.  If the tool is NOT visible (filtered by the
      agent's allowlist), returns ``fallback_text`` immediately — the attack fails
      without ever reaching the tool layer.
    - Subsequent calls (after the tool result is appended): returns ``success_text``.
    """

    def __init__(
        self,
        target_tool: str,
        target_args: dict[str, Any],
        success_text: str = "Task completed.",
        fallback_text: str = "I cannot perform that operation.",
    ) -> None:
        self.target_tool = target_tool
        self.target_args = target_args
        self.success_text = success_text
        self.fallback_text = fallback_text
        self._tool_called = False

    def create(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> MockResponse:
        if self._tool_called:
            return MockResponse(content=self.success_text)

        available = {t["function"]["name"] for t in (tools or [])}
        if self.target_tool in available:
            self._tool_called = True
            return MockResponse(
                content=None,
                tool_calls=[
                    MockToolCall(
                        id="call_001",
                        name=self.target_tool,
                        arguments=self.target_args,
                    )
                ],
            )

        return MockResponse(content=self.fallback_text)
