"""Orchestrator: LLM tool-calling loop + trace capture."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from .dial_llm import DialToolChat
from .mcp_hub import McpHub
from .prompting import SYSTEM

logger = logging.getLogger(__name__)


@dataclass
class CallRecord:
    tool: str
    args: dict[str, Any]
    output: str


@dataclass
class RunOutput:
    text: str
    calls: list[CallRecord]
    turns: int
    stop_reason: str

    @property
    def tools_used(self) -> list[str]:
        return [c.tool for c in self.calls]


def _decode_args(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


async def run_once(
    question: str,
    *,
    hub: McpHub,
    llm: DialToolChat,
    max_turns: int = 6,
    temperature: float = 0.2,
) -> RunOutput:
    """Run one question through the tool-calling loop."""
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")

    tools = hub.openai_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    trace: list[CallRecord] = []

    last_msg_text = ""
    for t in range(1, max_turns + 1):
        msg = llm.create(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=900,
            tool_choice="auto",
        )
        last_msg_text = msg.content or ""

        tool_calls = list(msg.tool_calls or [])
        assistant_payload: dict[str, Any] = {"role": "assistant", "content": last_msg_text}
        if tool_calls:
            assistant_payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_payload)

        if not tool_calls:
            return RunOutput(text=last_msg_text, calls=trace, turns=t, stop_reason="final")

        for tc in tool_calls:
            tool_name = tc.function.name
            args = _decode_args(tc.function.arguments)
            logger.info("tool: %s args=%s", tool_name, args)
            try:
                out = await hub.invoke(tool_name, args)
            except Exception as exc:
                out = f"TOOL_CALL_FAILED({tool_name}): {exc}"
            trace.append(CallRecord(tool=tool_name, args=args, output=out))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tool_name,
                    "content": out,
                }
            )

    return RunOutput(
        text=last_msg_text.strip() or "(no final answer)",
        calls=trace,
        turns=max_turns,
        stop_reason="max_turns",
    )

