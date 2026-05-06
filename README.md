# Agentic AI Weather & News Assistant (original rewrite)

A Python agent that answers questions about **current weather** and **latest news** using:

- A small **orchestrator** (`wx_news_assistant/`) that drives DIAL Azure OpenAI with *OpenAI-format tool calls*.
- Two **real MCP servers** (subprocess + stdio):
  - Open-Meteo weather (no key)
  - Google News RSS (no key)
- A small **evaluation suite** that measures:
  - Tool selection accuracy (quantitative)
  - Faithfulness (LLM-as-judge, 1–3)

## Architecture

```
User CLI (ask / chat)
        |
        v
Async Agent Loop  <----->  DIAL Azure OpenAI (gpt-4o, tool-calling)
        |
        +----- stdio ----->  servers/open_meteo_server.py        ---> Open-Meteo
        +----- stdio ----->  servers/google_news_rss_server.py   ---> Google News RSS
```

## Layout

```
ai_agentic/
  src/
    wx_news_assistant/  # orchestrator + CLI (argparse)
    servers/            # MCP servers (Open-Meteo + Google News RSS)
  eval/                 # dataset, runner, rubric, results/
  tests/                # offline smoke test
```

## Installation

```bash
cd ai_agentic
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
# then put your AZURE_OPENAI_API_KEY into .env
```

## Running

One-shot question:

```bash
python -m wx_news_assistant ask "What is the weather in Tokyo right now?"
```

Show the tool-call trace:

```bash
python -m wx_news_assistant ask "Latest AI news?" --trace
```

Interactive REPL:

```bash
python -m wx_news_assistant chat
```

Type `exit` or `quit` to leave.

## Sample questions

- `What is the weather in London?`
- `Give me a 3-day forecast for Paris.`
- `Top news headlines today.`
- `Search news about artificial intelligence.`
- `Weather in Berlin and the latest news from Germany.`

## Evaluation

Run the full eval suite (16 questions):

```bash
python eval/run_eval.py
```

The dataset file is a single JSON array at `eval/dataset.json` (not JSONL).

Useful flags:

```bash
python eval/run_eval.py --limit 5         # smoke test on first 5 rows
python eval/run_eval.py --no-judge        # skip the LLM-as-judge metric
python eval/run_eval.py --output eval/results/my_run.json
```

The runner prints a per-question table, then writes:

- `eval/results/eval_<timestamp>.json` -- full machine-readable report
- `eval/results/RESULTS.md` -- human-readable markdown summary

### Metrics

| Metric | Type | Description |
| --- | --- | --- |
| **Tool Selection Accuracy** | Quantitative | Fraction of questions where the agent chose the correct tool category: `weather`, `news`, `both`, or `none` (deterministic from the tool-call trace). |
| **Faithfulness (1-3)** | Qualitative (LLM-as-judge) | Score from a separate LLM call evaluating whether each claim in the answer is grounded in the tool outputs. Rubric in [eval/rubric.md](eval/rubric.md). |

### Sample run

A baseline run on the bundled dataset (`gpt-4o` on DIAL, judge: same model):

```
Count: 16
Tool Selection Accuracy : 100.0%
Must-mention Pass Rate: 100.0%
Faithfulness mean (1-3): 2.94 (16 judged)
```

Full per-question breakdown lives in [eval/results/RESULTS.md](eval/results/RESULTS.md)
after a run.

## Tests

```bash
pytest tests/
```

The smoke test spawns the weather MCP server in a subprocess and calls
`weather_now({"city": "Berlin"})` via MCP to make sure the tool wiring works
end to end without exercising the LLM.
