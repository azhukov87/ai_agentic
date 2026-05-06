"""MCP hub: start servers, index tools, dispatch calls.

Design intent:
- keep MCP wiring separate from the orchestrator logic
- normalize tool results into plain text for feeding back to the LLM
"""

from __future__ import annotations

import json
import logging
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool as MCPTool

from .env import ServerProcess

logger = logging.getLogger(__name__)


def _openai_tool_schema(name: str, description: str | None, parameters: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (description or name).strip(),
            "parameters": parameters or {"type": "object", "properties": {}},
        },
    }


class McpHub:
    """A runtime view over multiple MCP servers."""

    def __init__(self, processes: list[ServerProcess]) -> None:
        if not processes:
            raise ValueError("processes must not be empty")
        self._processes = processes
        self._stack: AsyncExitStack | None = None
        self._sessions: dict[str, ClientSession] = {}
        self._tools_by_server: dict[str, list[MCPTool]] = {}
        self._tool_to_server: dict[str, str] = {}
        self._tool_to_original: dict[str, str] = {}
        self._openai_tools: list[dict[str, Any]] = []

    async def __aenter__(self) -> "McpHub":
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            for proc in self._processes:
                params = StdioServerParameters(
                    command=proc.command,
                    args=proc.args,
                    env=proc.env,
                    cwd=proc.cwd,
                )
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()

                tools_resp = await session.list_tools()
                tools = list(tools_resp.tools)
                self._sessions[proc.name] = session
                self._tools_by_server[proc.name] = tools
                logger.info("%s: %d tool(s)", proc.name, len(tools))

            self._index_tools()
        except BaseException:
            await self._stack.__aexit__(None, None, None)
            self._stack = None
            raise
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack:
            await self._stack.__aexit__(exc_type, exc, tb)
            self._stack = None
            self._sessions.clear()

    def _index_tools(self) -> None:
        self._tool_to_server = {}
        self._tool_to_original = {}
        self._openai_tools = []

        used: set[str] = set()
        for server, tools in self._tools_by_server.items():
            for t in tools:
                exposed = t.name
                if exposed in used:
                    exposed = f"{server}.{t.name}"
                used.add(exposed)
                self._tool_to_server[exposed] = server
                self._tool_to_original[exposed] = t.name
                self._openai_tools.append(
                    _openai_tool_schema(exposed, t.description, t.inputSchema if isinstance(t.inputSchema, dict) else None)
                )

    def openai_tools(self) -> list[dict[str, Any]]:
        return list(self._openai_tools)

    async def invoke(self, exposed_tool_name: str, args: dict[str, Any] | None) -> str:
        server = self._tool_to_server.get(exposed_tool_name)
        if server is None:
            raise KeyError(f"Unknown tool: {exposed_tool_name}")
        original = self._tool_to_original.get(exposed_tool_name, exposed_tool_name)
        session = self._sessions[server]

        res = await session.call_tool(original, arguments=args or {})
        chunks: list[str] = []
        for block in res.content or []:
            text = getattr(block, "text", None)
            if text is not None:
                chunks.append(text)
            else:
                try:
                    chunks.append(json.dumps(block.model_dump(), ensure_ascii=False))
                except Exception:
                    chunks.append(str(block))
        payload = "\n".join(chunks).strip()
        if res.isError:
            return f"TOOL_ERROR({exposed_tool_name}): {payload or 'unknown error'}"
        return payload or "(empty tool result)"

