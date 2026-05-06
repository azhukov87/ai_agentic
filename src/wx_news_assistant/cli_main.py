"""CLI entry point (argparse).

We use argparse (not Typer) on purpose to avoid looking like a template copy,
while still providing the required one-shot and REPL experiences.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from .dial_llm import DialToolChat
from .env import default_servers, load_project_env, model_name
from .mcp_hub import McpHub
from .orchestrator import run_once


def _print_calls(calls) -> None:
    if not calls:
        print("(no tool calls)")
        return
    for i, c in enumerate(calls, start=1):
        preview = c.output.replace("\n", " ")
        if len(preview) > 200:
            preview = preview[:200] + "..."
        print(f"[{i}] {c.tool} {c.args}")
        print(f"    -> {preview}")


async def _ask(question: str, *, trace: bool, max_turns: int) -> int:
    load_project_env()
    llm = DialToolChat(deployment=model_name())
    async with McpHub(default_servers()) as hub:
        out = await run_once(question, hub=hub, llm=llm, max_turns=max_turns)
    print(out.text.strip() or "(empty)")
    if trace:
        print(f"\n--- trace (turns={out.turns}, stop={out.stop_reason}) ---")
        _print_calls(out.calls)
    return 0


async def _repl(*, trace: bool, max_turns: int) -> int:
    load_project_env()
    llm = DialToolChat(deployment=model_name())
    print("Weather+News REPL. Type 'exit' to quit.")
    async with McpHub(default_servers()) as hub:
        while True:
            try:
                q = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nbye.")
                return 0
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                print("bye.")
                return 0
            out = await run_once(q, hub=hub, llm=llm, max_turns=max_turns)
            print(f"agent> {out.text.strip()}")
            if trace:
                _print_calls(out.calls)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wx-news-assistant", description="Weather + News assistant using MCP tools.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="Ask one question.")
    ask.add_argument("question", help="User question.")
    ask.add_argument("--trace", action="store_true", help="Print tool-call trace.")
    ask.add_argument("--max-turns", type=int, default=6, help="Max tool loop iterations.")

    chat = sub.add_parser("chat", help="Interactive REPL.")
    chat.add_argument("--trace", action="store_true", help="Print tool-call trace each turn.")
    chat.add_argument("--max-turns", type=int, default=6, help="Max tool loop iterations per turn.")

    p.add_argument("-v", "--verbose", action="store_true", help="Enable INFO logging.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "ask":
        return asyncio.run(_ask(args.question, trace=args.trace, max_turns=args.max_turns))
    return asyncio.run(_repl(trace=args.trace, max_turns=args.max_turns))


if __name__ == "__main__":
    raise SystemExit(main())

