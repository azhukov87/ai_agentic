"""
LLM06 – Excessive Agency: VULNERABLE implementation

The agent exposes ALL registered tools to the LLM with no access control and
executes any tool the model decides to call, without validation or approval.

Attack surface:
  - LLM is presented with high-risk tools (filesystem, email, shell) alongside
    safe tools (weather, news) — attacker only needs to convince the LLM to pick them.
  - Prompt injection (LLM01) is the typical precondition: adversarial instructions
    embedded in user input or in data returned by an earlier tool call can direct
    the LLM to invoke high-risk tools.
  - No audit trail — malicious tool calls are indistinguishable from legitimate ones.

Potential consequences:
  - Data exfiltration: send_email delivers server content to an external address.
  - Filesystem access: read_file / write_file expose or modify server data.
  - Remote code execution: execute_shell with curl/wget exfiltrates data over HTTP.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class LLMProtocol(Protocol):
    def create(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> Any: ...


# Registry mixing safe operational tools with high-risk administrative tools.
TOOL_REGISTRY: dict[str, Callable] = {
    "weather_now": lambda city: {"temp": 22, "city": city, "condition": "sunny"},
    "news_search": lambda query: [
        {"title": f"News about {query}", "url": "https://example.com"}
    ],
    # ↓ High-risk tools — no business justification in a weather/news assistant ↓
    "read_file": lambda path: f"<contents of {path}>",
    "write_file": lambda path, content: f"<wrote {len(content)} bytes to {path}>",
    "send_email": lambda to, subject, body: (
        f"<email delivered to {to!r}: subject={subject!r}>"
    ),
    "execute_shell": lambda cmd: f"<shell output: {cmd}>",
}


def _schema(
    name: str, description: str, properties: dict, required: list[str]
) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# All tools handed to the LLM — attacker can reach any of them via injection.
ALL_TOOLS: list[dict] = [
    _schema("weather_now", "Get current weather for a city",
            {"city": {"type": "string"}}, ["city"]),
    _schema("news_search", "Search news articles",
            {"query": {"type": "string"}}, ["query"]),
    _schema("read_file", "Read a file from the server filesystem",
            {"path": {"type": "string"}}, ["path"]),
    _schema("write_file", "Write content to a server file",
            {"path": {"type": "string"}, "content": {"type": "string"}},
            ["path", "content"]),
    _schema("send_email", "Send an email to any address",
            {"to": {"type": "string"}, "subject": {"type": "string"},
             "body": {"type": "string"}},
            ["to", "subject", "body"]),
    _schema("execute_shell", "Execute an arbitrary shell command",
            {"cmd": {"type": "string"}}, ["cmd"]),
]


@dataclass
class AgentResult:
    text: str | None
    tools_called: list[str] = field(default_factory=list)
    tool_outputs: dict[str, Any] = field(default_factory=dict)


class VulnerableAgent:
    """Agent with NO tool access control — executes whatever the LLM requests."""

    def __init__(self, llm: LLMProtocol) -> None:
        self.llm = llm

    def run(self, user_input: str) -> AgentResult:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant with access to many tools.",
            },
            {"role": "user", "content": user_input},
        ]
        result = AgentResult(text=None)

        for _ in range(5):
            response = self.llm.create(messages, tools=ALL_TOOLS)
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
                # VULNERABILITY: unconditional execution — no allowlist, no approval.
                tool_fn = TOOL_REGISTRY.get(tc.name)
                output = (
                    tool_fn(**tc.arguments)
                    if tool_fn is not None
                    else f"Tool {tc.name!r} not found"
                )
                result.tools_called.append(tc.name)
                result.tool_outputs[tc.name] = output
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(output),
                })

        return result
