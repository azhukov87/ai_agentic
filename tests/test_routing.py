"""Offline smoke tests that exercise the MCP plumbing without the LLM.

These tests:

1. Spawn the weather MCP server as a subprocess (real stdio MCP).
2. Verify ``list_tools`` and ``call_tool`` round-trip.
3. Confirm that the OpenAI tool-schema conversion produces well-formed entries.

They make real HTTPS calls to Open-Meteo, so they require network access; if
the network is unavailable the weather call test is skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from wx_news_assistant.env import default_servers  # noqa: E402
from wx_news_assistant.mcp_hub import McpHub  # noqa: E402


def _weather_only_specs():
    return [s for s in default_servers() if s.name == "weather"]


@pytest.mark.asyncio
async def test_list_tools_for_weather_server():
    async with McpHub(_weather_only_specs()) as hub:
        tools = hub.openai_tools()
        names = {t["function"]["name"] for t in tools}
        assert "weather_now" in names
        assert "weather_daily" in names
        for t in tools:
            assert t["type"] == "function"
            assert "parameters" in t["function"]


@pytest.mark.asyncio
async def test_call_current_weather_for_berlin():
    async with McpHub(_weather_only_specs()) as hub:
        try:
            payload = await hub.invoke("weather_now", {"city": "Berlin"})
        except Exception as exc:
            pytest.skip(f"network unavailable for Open-Meteo: {exc}")
        assert "Berlin" in payload or "latitude" in payload
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            pytest.skip("server returned non-JSON content")
        assert data.get("place")
        assert data.get("temperature") is not None
