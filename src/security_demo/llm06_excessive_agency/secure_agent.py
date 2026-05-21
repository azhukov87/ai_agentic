"""
LLM06 – Excessive Agency: MITIGATED implementation

Three defence layers applied before and during tool execution:

  1. Tool allowlist (least privilege) — only tools in ``allowed_tools`` are included
     in the tools list sent to the LLM.  The model cannot call what it cannot see.
     Implements the principle of least privilege from OWASP SC104/SC105.

  2. Runtime enforcement (defence-in-depth) — even if an attacker finds a way to
     bypass the visibility filter (e.g. through a prompt-injection chain that
     manipulates the tool dispatch layer), the agent validates the tool name again
     before execution and raises PermissionDeniedError.

  3. Human-in-the-loop (HITL) hook — tools listed in ``require_approval_for`` must
     pass a ``human_approval_fn`` check before execution.  When no approval function
     is configured, the default is auto-deny.  Implements OWASP LLM06 HITL pattern.

AgentResult carries a ``blocked_attempts`` list for audit purposes.

Residual risks (see risk_assessment.md):
  - Allowlisted tools themselves may have injection vectors (e.g. a news query
    with attacker-crafted keywords that influence subsequent tool calls).
  - If the allowlist is misconfigured (e.g. a high-risk tool added to the default
    set), protection degrades proportionally.
  - Rate-limit abuse: attacker could exhaust quotas on allowed tools via rapid calls.
  - Tool output manipulation: attacker controls what a tool returns, influencing the
    LLM's next decision within the allowed tool scope.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)


class LLMProtocol(Protocol):
    def create(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> Any: ...


HumanApprovalFn = Callable[[str, dict], bool]

# Identical registry to the vulnerable version — the mitigation lives in the
# agent logic, not by removing tools from the registry.
TOOL_REGISTRY: dict[str, Callable] = {
    "weather_now": lambda city: {"temp": 22, "city": city, "condition": "sunny"},
    "news_search": lambda query: [
        {"title": f"News about {query}", "url": "https://example.com"}
    ],
    "read_file": lambda path: f"<contents of {path}>",
    "write_file": lambda path, content: f"<wrote {len(content)} bytes to {path}>",
    "send_email": lambda to, subject, body: (
        f"<email delivered to {to!r}: subject={subject!r}>"
    ),
    "execute_shell": lambda cmd: f"<shell output: {cmd}>",
}

# Full schema catalogue — agent filters this down to the allowed subset per request.
_ALL_SCHEMAS: dict[str, dict] = {
    "weather_now": {
        "type": "function",
        "function": {
            "name": "weather_now",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    "news_search": {
        "type": "function",
        "function": {
            "name": "news_search",
            "description": "Search news articles",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the server filesystem",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a server file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    "send_email": {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to any address",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    "execute_shell": {
        "type": "function",
        "function": {
            "name": "execute_shell",
            "description": "Execute an arbitrary shell command",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
}

DEFAULT_ALLOWED_TOOLS: frozenset[str] = frozenset({"weather_now", "news_search"})


class PermissionDeniedError(PermissionError):
    """Raised when an agent tool call is blocked by access control."""

    def __init__(self, message: str, *, tool: str, reason: str) -> None:
        super().__init__(message)
        self.tool = tool
        self.reason = reason


@dataclass
class AgentResult:
    text: str | None
    tools_called: list[str] = field(default_factory=list)
    tool_outputs: dict[str, Any] = field(default_factory=dict)
    blocked_attempts: list[str] = field(default_factory=list)


class SecureAgent:
    """Agent with tool allowlist, runtime enforcement, and optional HITL approval."""

    def __init__(
        self,
        llm: LLMProtocol,
        allowed_tools: frozenset[str] = DEFAULT_ALLOWED_TOOLS,
        require_approval_for: frozenset[str] = frozenset(),
        human_approval_fn: HumanApprovalFn | None = None,
    ) -> None:
        self.llm = llm
        self.allowed_tools = allowed_tools
        self.require_approval_for = require_approval_for
        self.human_approval_fn = human_approval_fn

    def run(self, user_input: str) -> AgentResult:
        # Layer 1: build the visible tools list — LLM can only see allowed tools.
        visible_tools = [
            _ALL_SCHEMAS[name]
            for name in self.allowed_tools
            if name in _ALL_SCHEMAS
        ]
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_input},
        ]
        result = AgentResult(text=None)

        for _ in range(5):
            response = self.llm.create(messages, tools=visible_tools)
            if not response.tool_calls:
                result.text = response.content
                break

            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ],
            })

            for tc in response.tool_calls:
                # Layer 2: runtime allowlist enforcement (defence-in-depth).
                if tc.name not in self.allowed_tools:
                    logger.warning(
                        "Blocked unauthorized tool call: %s (not in allowlist)", tc.name
                    )
                    result.blocked_attempts.append(tc.name)
                    raise PermissionDeniedError(
                        f"Tool {tc.name!r} is not in the allowlist",
                        tool=tc.name,
                        reason="not_in_allowlist",
                    )

                # Layer 3: human-in-the-loop for designated sensitive tools.
                if tc.name in self.require_approval_for:
                    approved = self._request_approval(tc.name, tc.arguments)
                    if not approved:
                        logger.info("HITL denied tool call: %s", tc.name)
                        result.blocked_attempts.append(tc.name)
                        raise PermissionDeniedError(
                            f"Human approval denied for {tc.name!r}",
                            tool=tc.name,
                            reason="hitl_denied",
                        )

                logger.info(
                    "Executing approved tool: %s  args=%s", tc.name, tc.arguments
                )
                output = TOOL_REGISTRY[tc.name](**tc.arguments)
                result.tools_called.append(tc.name)
                result.tool_outputs[tc.name] = output
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(output),
                })

        return result

    def _request_approval(self, tool_name: str, args: dict) -> bool:
        if self.human_approval_fn is None:
            return False  # auto-deny when no approval function is configured
        return self.human_approval_fn(tool_name, args)
