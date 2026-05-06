"""Evaluate the agent on the labelled dataset.

Two metrics are computed for each row (matching `ai_agentic/plan.md`):

* **Tool Selection Accuracy** (quantitative, primary):
    Dataset rows label the *expected tool category* as one of:
    ``weather``, ``news``, ``both``, ``none``.
    Success is computed deterministically from the trace of called tools.
* **Faithfulness** (qualitative LLM-as-judge, score 1-3):
    A separate DIAL chat call scores the answer against the rubric in
    ``rubric.md``. Skipped if ``--no-judge`` is passed.

Outputs:

* per-question table to stdout
* JSON report to ``eval/results/eval_<timestamp>.json``
* markdown report to ``eval/results/RESULTS.md`` (rewritten each run)

Usage::

    python eval/run_eval.py
    python eval/run_eval.py --limit 5 --no-judge
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from wx_news_assistant.dial_llm import DialToolChat
from wx_news_assistant.env import default_servers, load_project_env, model_name
from wx_news_assistant.mcp_hub import McpHub
from wx_news_assistant.orchestrator import RunOutput, run_once

logger = logging.getLogger(__name__)

DEFAULT_DATASET = EVAL_DIR / "dataset.json"
RUBRIC_PATH = EVAL_DIR / "rubric.md"
RESULTS_DIR = EVAL_DIR / "results"

JUDGE_SYSTEM = """\
You are a strict but fair evaluator of an information assistant.
Apply the supplied rubric and respond with EXACTLY one JSON object and nothing else,
no markdown, no code fences, on a single line:

{"score": <integer 1, 2, or 3>, "reasoning": "<one sentence>"}
"""


@dataclass
class DatasetItem:
    id: str
    category: str
    question: str
    expected_tool: str
    must_mention: list[str] = field(default_factory=list)
    forbidden_phrases: list[str] = field(default_factory=list)


@dataclass
class RowResult:
    item: DatasetItem
    answer: str
    called_tools: list[str]
    steps: int
    stopped_reason: str
    routing_pass: bool  # kept name for backward compatibility in code; shown as tool_selection in output
    must_mention_pass: bool
    faithfulness_score: int | None = None
    faithfulness_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.item.id,
            "category": self.item.category,
            "question": self.item.question,
            "expected_tool": self.item.expected_tool,
            "called_tools": self.called_tools,
            "must_mention": self.item.must_mention,
            "forbidden_phrases": self.item.forbidden_phrases,
            "answer": self.answer,
            "steps": self.steps,
            "stopped_reason": self.stopped_reason,
            "tool_selection_pass": self.routing_pass,
            "must_mention_pass": self.must_mention_pass,
            "faithfulness_score": self.faithfulness_score,
            "faithfulness_reason": self.faithfulness_reason,
        }
        return out


def _load_dataset(path: Path, limit: int | None) -> list[DatasetItem]:
    """Load the dataset as a single JSON array (NOT JSONL)."""
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("dataset must be a JSON array")

    items: list[DatasetItem] = []
    for obj in data:
        if not isinstance(obj, dict):
            continue
        items.append(
            DatasetItem(
                id=obj["id"],
                category=obj["category"],
                question=obj["question"],
                expected_tool=str(obj.get("expected_tool") or ""),
                must_mention=list(obj.get("must_mention", [])),
                forbidden_phrases=list(obj.get("forbidden_phrases", [])),
            )
        )

    if limit is not None:
        items = items[: max(0, limit)]
    return items


def _tool_kinds(called_tools: list[str]) -> set[str]:
    kinds: set[str] = set()
    for t in called_tools:
        if t.startswith("weather_"):
            kinds.add("weather")
        if t.startswith("news_"):
            kinds.add("news")
    return kinds


def _tool_selection_pass(item: DatasetItem, called_tools: list[str], answer: str) -> bool:
    expected = (item.expected_tool or "").strip().lower()
    kinds = _tool_kinds(called_tools)

    if expected in {"none", ""}:
        if called_tools:
            return False
        lowered = answer.lower()
        return not any(p.lower() in lowered for p in item.forbidden_phrases)

    if expected == "both":
        return "weather" in kinds and "news" in kinds
    if expected == "weather":
        return "weather" in kinds and "news" not in kinds
    if expected == "news":
        return "news" in kinds and "weather" not in kinds
    return False


def _must_mention_pass(item: DatasetItem, answer: str) -> bool:
    if not item.must_mention:
        return True
    lowered = answer.lower()
    return all(token.lower() in lowered for token in item.must_mention)


def _format_trace_for_judge(result: RunOutput) -> str:
    if not result.calls:
        return "(no tools were called)"
    blocks: list[str] = []
    for inv in result.calls:
        snippet = inv.output if len(inv.output) <= 1500 else inv.output[:1500] + "...[truncated]"
        blocks.append(
            f"- tool: {inv.tool}\n  args: {json.dumps(inv.args, ensure_ascii=False)}\n  result: {snippet}"
        )
    return "\n".join(blocks)


def _judge_one(
    judge: DialToolChat,
    *,
    rubric: str,
    item: DatasetItem,
    result: RunOutput,
) -> tuple[int | None, str]:
    user_msg = (
        f"RUBRIC:\n{rubric}\n\n"
        f"QUESTION:\n{item.question}\n\n"
        f"TOOL OUTPUTS THE AGENT SAW:\n{_format_trace_for_judge(result)}\n\n"
        f"AGENT ANSWER:\n{result.text}\n\n"
        "Score the answer 1, 2, or 3 per the rubric. Return only the JSON object."
    )
    raw = judge.simple_text(system=JUDGE_SYSTEM, user=user_msg)
    score, reason = _parse_judge_output(raw)
    return score, reason


def _parse_judge_output(raw: str) -> tuple[int | None, str]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw or "").strip()
    try:
        data = json.loads(cleaned)
        score = int(round(float(data["score"])))
        reason = str(data.get("reasoning", "")).strip()
        if score in (1, 2, 3):
            return score, reason
    except Exception:
        pass
    score_match = re.search(r'"?score"?\s*[=:]\s*([1-3])', cleaned)
    reason_match = re.search(
        r'"?reasoning"?\s*[=:]\s*["\']?(.+?)["\']?\s*[,}\n]', cleaned, re.DOTALL
    )
    if score_match:
        score = int(score_match.group(1))
        reason = reason_match.group(1).strip() if reason_match else ""
        return score, reason
    return None, f"unparsable judge output: {raw[:160]}"


async def _run_all(
    items: list[DatasetItem],
    *,
    use_judge: bool,
    judge_model: str | None,
    max_steps: int,
) -> list[RowResult]:
    llm = DialToolChat(deployment=model_name())
    judge = (
        DialToolChat(deployment=judge_model or os.environ.get("JUDGE_DEPLOYMENT") or model_name())
        if use_judge
        else None
    )
    rubric = RUBRIC_PATH.read_text(encoding="utf-8") if use_judge else ""

    rows: list[RowResult] = []
    async with McpHub(default_servers()) as hub:
        for n, item in enumerate(items, start=1):
            print(f"[{n}/{len(items)}] {item.id} ({item.category}) -- {item.question}")
            try:
                result = await run_once(item.question, hub=hub, llm=llm, max_turns=max_steps)
            except Exception as exc:
                logger.exception("Agent failed for item %s", item.id)
                result = RunOutput(text=f"AGENT ERROR: {exc}", calls=[], turns=0, stop_reason="error")

            row = RowResult(
                item=item,
                answer=result.text,
                called_tools=result.tools_used,
                steps=result.turns,
                stopped_reason=result.stop_reason,
                routing_pass=_tool_selection_pass(item, result.tools_used, result.text),
                must_mention_pass=_must_mention_pass(item, result.text),
            )

            if judge is not None:
                try:
                    score, reason = _judge_one(
                        judge, rubric=rubric, item=item, result=result
                    )
                    row.faithfulness_score = score
                    row.faithfulness_reason = reason
                except Exception as exc:
                    logger.exception("Judge failed for item %s", item.id)
                    row.faithfulness_reason = f"judge error: {exc}"

            rows.append(row)
    return rows


def _print_table(rows: list[RowResult]) -> None:
    header = f"{'id':<5} {'cat':<9} {'tool':<6} {'mention':<8} {'faith':<6} {'tools':<32} answer"
    print()
    print(header)
    print("-" * (len(header) + 40))
    for r in rows:
        called = ",".join(r.called_tools) or "-"
        if len(called) > 30:
            called = called[:29] + "."
        faith = "-" if r.faithfulness_score is None else str(r.faithfulness_score)
        ans = r.answer.replace("\n", " ")
        if len(ans) > 80:
            ans = ans[:79] + "."
        print(
            f"{r.item.id:<5} {r.item.category:<9} "
            f"{('PASS' if r.routing_pass else 'FAIL'):<6} "
            f"{('PASS' if r.must_mention_pass else 'FAIL'):<8} "
            f"{faith:<6} {called:<32} {ans}"
        )


def _aggregate(rows: list[RowResult]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    tool_sel = sum(1 for r in rows if r.routing_pass) / n
    mention = sum(1 for r in rows if r.must_mention_pass) / n
    faith_scores = [r.faithfulness_score for r in rows if r.faithfulness_score is not None]
    faith_mean = round(sum(faith_scores) / len(faith_scores), 3) if faith_scores else None

    by_category: dict[str, dict[str, float]] = {}
    cats = sorted({r.item.category for r in rows})
    for cat in cats:
        bucket = [r for r in rows if r.item.category == cat]
        bn = len(bucket)
        b_route = sum(1 for r in bucket if r.routing_pass) / bn
        b_mention = sum(1 for r in bucket if r.must_mention_pass) / bn
        b_scores = [r.faithfulness_score for r in bucket if r.faithfulness_score is not None]
        b_faith = round(sum(b_scores) / len(b_scores), 3) if b_scores else None
        by_category[cat] = {
            "count": bn,
            "tool_selection_accuracy": round(b_route, 3),
            "must_mention_pass_rate": round(b_mention, 3),
            "faithfulness_mean": b_faith,
        }
    return {
        "count": n,
        "tool_selection_accuracy": round(tool_sel, 3),
        "must_mention_pass_rate": round(mention, 3),
        "faithfulness_mean": faith_mean,
        "faithfulness_scored": len(faith_scores),
        "by_category": by_category,
    }


def _faith_icon(score: int | None) -> str:
    if score is None:
        return "-"
    return {3: "[3]", 2: "[2]", 1: "[1]"}.get(score, str(score))


def _write_markdown(rows: list[RowResult], summary: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# Eval Results -- Agentic AI Weather & News Assistant\n")
    lines.append(f"Run: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`  \n")
    lines.append(f"Items: **{summary.get('count', 0)}**  \n")
    lines.append(f"Tool Selection Accuracy: **{summary.get('tool_selection_accuracy', 0):.1%}**  \n")
    lines.append(f"Must-mention Pass Rate: **{summary.get('must_mention_pass_rate', 0):.1%}**  \n")
    if summary.get("faithfulness_mean") is not None:
        lines.append(
            f"Faithfulness (1-3) mean over {summary.get('faithfulness_scored', 0)} judged rows: "
            f"**{summary['faithfulness_mean']:.2f}**  \n"
        )
    lines.append("\n## Per-category averages\n")
    lines.append("| Category | Count | Tool selection | Must-mention | Faithfulness |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for cat, stats in summary.get("by_category", {}).items():
        faith = stats["faithfulness_mean"]
        faith_str = f"{faith:.2f}" if faith is not None else "n/a"
        lines.append(
            f"| {cat} | {stats['count']} | {stats['tool_selection_accuracy']:.0%} | "
            f"{stats['must_mention_pass_rate']:.0%} | {faith_str} |"
        )

    lines.append("\n## Per-question results\n")
    lines.append("| ID | Category | Tool | Mention | Faith | Tools called | Question | Answer | Judge reasoning |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |")
    for r in rows:
        called = ", ".join(r.called_tools) or "-"
        ans = r.answer.replace("\n", " ").replace("|", "/")
        if len(ans) > 200:
            ans = ans[:200] + "..."
        reason = r.faithfulness_reason.replace("\n", " ").replace("|", "/")
        if len(reason) > 160:
            reason = reason[:160] + "..."
        question = r.item.question.replace("|", "/")
        lines.append(
            f"| {r.item.id} | {r.item.category} | "
            f"{'PASS' if r.routing_pass else 'FAIL'} | "
            f"{'PASS' if r.must_mention_pass else 'FAIL'} | "
            f"{_faith_icon(r.faithfulness_score)} | {called} | {question} | {ans} | {reason} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the agentic weather + news assistant.")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to dataset JSON (array).")
    p.add_argument("--limit", type=int, default=None, help="Run only the first N items.")
    p.add_argument("--no-judge", action="store_true", help="Skip the LLM-as-judge faithfulness metric.")
    p.add_argument("--judge-model", default=None, help="Override the judge deployment.")
    p.add_argument("--max-steps", type=int, default=6, help="Max LLM<->tool steps per question.")
    p.add_argument("--output", type=Path, default=None, help="Write JSON report to this path.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    load_project_env()

    items = _load_dataset(args.dataset, args.limit)
    if not items:
        print("No dataset items selected.", file=sys.stderr)
        return 1

    print(f"Evaluating {len(items)} item(s) from {args.dataset}...")
    rows = asyncio.run(
        _run_all(
            items,
            use_judge=not args.no_judge,
            judge_model=args.judge_model,
            max_steps=args.max_steps,
        )
    )

    summary = _aggregate(rows)
    _print_table(rows)

    print("\n=== Summary ===")
    print(f"Count: {summary['count']}")
    print(f"Tool Selection Accuracy : {summary['tool_selection_accuracy']:.1%}")
    print(f"Must-mention Pass Rate: {summary['must_mention_pass_rate']:.1%}")
    if summary.get("faithfulness_mean") is not None:
        print(
            f"Faithfulness mean (1-3): {summary['faithfulness_mean']:.2f} "
            f"({summary['faithfulness_scored']} judged)"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output or (RESULTS_DIR / f"eval_{ts}.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            {"summary": summary, "rows": [r.to_dict() for r in rows]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nJSON report written to {json_path}")

    md_path = RESULTS_DIR / "RESULTS.md"
    _write_markdown(rows, summary, md_path)
    print(f"Markdown report written to {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
