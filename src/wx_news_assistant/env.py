"""Environment / configuration helpers."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"


def load_project_env() -> None:
    """Load `.env` from the project root (if present)."""
    load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class ServerProcess:
    name: str
    command: str
    args: list[str]
    cwd: str | None = None
    env: dict[str, str] | None = None


def python_cmd() -> str:
    return sys.executable or "python"


def default_servers() -> list[ServerProcess]:
    """Weather + news MCP servers spawned as subprocesses over stdio."""
    py = python_cmd()
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    return [
        ServerProcess(
            name="weather",
            command=py,
            args=[str(SRC_ROOT / "servers" / "open_meteo_server.py")],
            env=env,
        ),
        ServerProcess(
            name="news",
            command=py,
            args=[str(SRC_ROOT / "servers" / "google_news_rss_server.py")],
            env=env,
        ),
    ]


def model_name() -> str:
    return os.environ.get("LLM_DEPLOYMENT") or "gpt-4o"


def model_api_version() -> str:
    return os.environ.get("LLM_API_VERSION") or os.environ.get("AZURE_OPENAI_API_VERSION") or "2024-10-21"


def dial_endpoint() -> str:
    return (os.environ.get("AZURE_OPENAI_ENDPOINT") or "https://ai-proxy.lab.epam.com").rstrip("/")


def api_key() -> str:
    key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise KeyError("Set AZURE_OPENAI_API_KEY (or OPENAI_API_KEY) for DIAL access.")
    return key

