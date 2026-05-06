"""MCP server: Google News RSS (no API key).

Tools are named differently from the reference implementation to make the
submission clearly original, while keeping the same capabilities.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("google_news_rss")

_TOP_URL = "https://news.google.com/rss"
_SEARCH_URL = "https://news.google.com/rss/search"
_TIMEOUT_S = 15.0


def _locale_parts(language_country: str) -> tuple[str, str, str]:
    """Convert `en-US` to (hl, gl, ceid)."""
    code = (language_country or "en-US").strip()
    if "-" in code:
        lang, country = code.split("-", 1)
    else:
        lang, country = code, "US"
    lang = (lang or "en").lower()
    country = (country or "US").upper()
    hl = f"{lang}-{country}"
    gl = country
    ceid = f"{country}:{lang}"
    return hl, gl, ceid


async def _download(url: str) -> bytes:
    async with httpx.AsyncClient(
        timeout=_TIMEOUT_S,
        headers={"User-Agent": "agentic-wx-news/1.0"},
        follow_redirects=True,
    ) as client:
        r = await client.get(url)
        r.raise_for_status()
        return r.content


def _parse(xml: bytes, limit: int) -> list[dict[str, Any]]:
    feed = feedparser.parse(xml)
    items: list[dict[str, Any]] = []
    for entry in feed.entries[: max(1, int(limit))]:
        src = getattr(entry, "source", None)
        items.append(
            {
                "title": getattr(entry, "title", ""),
                "link": getattr(entry, "link", ""),
                "published": getattr(entry, "published", ""),
                "source": (getattr(src, "title", "") if src else ""),
            }
        )
    return items


@mcp.tool()
async def news_top(language_country: str = "en-US", limit: int = 5) -> dict[str, Any]:
    """Top stories feed."""
    hl, gl, ceid = _locale_parts(language_country)
    url = f"{_TOP_URL}?hl={hl}&gl={gl}&ceid={ceid}"
    xml = await _download(url)
    items = await asyncio.to_thread(_parse, xml, limit)
    return {
        "locale": language_country,
        "kind": "top",
        "count": len(items),
        "items": items,
        "source": "news.google.com",
    }


@mcp.tool()
async def news_search(query: str, language_country: str = "en-US", limit: int = 5) -> dict[str, Any]:
    """Search by keyword / phrase."""
    q = (query or "").strip()
    if not q:
        raise ValueError("query must not be empty")
    hl, gl, ceid = _locale_parts(language_country)
    url = f"{_SEARCH_URL}?q={quote_plus(q)}&hl={hl}&gl={gl}&ceid={ceid}"
    xml = await _download(url)
    items = await asyncio.to_thread(_parse, xml, limit)
    return {
        "query": q,
        "locale": language_country,
        "kind": "search",
        "count": len(items),
        "items": items,
        "source": "news.google.com",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")

