# Week 10 — LLM Gateway & Routing (completed)

Completed version of the starter: task-aware routing, single fallback, offline tests and a
benchmark. See [`writeup.md`](writeup.md) for config, measured results and the policy.

## Configuration (env only — no keys or model ids are hard-coded beyond local defaults)
| Variable | Default | Role |
|---|---|---|
| `EASY_MODEL` | `ollama_chat/gemma3:4b` | sentiment (easy) |
| `HARD_MODEL` | `ollama_chat/gemma3:12b` | bug explanation (hard) |
| `FALLBACK_MODEL` | `ollama_chat/llama3.1:8b` | one retry on any primary error/timeout |
| `GATEWAY_TIMEOUT` | `120` | per-call timeout, seconds |

Hosted keys (`OPENAI_API_KEY`, ...) are read by LiteLLM from the environment; `.env` is
git-ignored.

## Run
```bash
pip install -r requirements.txt
python gateway_app.py      # one call per task
python benchmark.py        # 10 inputs/task + strong-model baseline + fallback demo -> results/
pytest -q                  # offline tests (litellm mocked)
```

---

## Original starter notes

A skeleton with two LLM tasks (easy: sentiment, hard: bug-explanation) routed through one
`call_model` choke point via **LiteLLM**. You fill in the routing and fallback.

## Setup
```bash
pip install -r requirements.txt
# set the keys your providers need, e.g.:
export OPENAI_API_KEY=...
python gateway_app.py
```
Tip: point `EASY_MODEL` at a local **Ollama** model (`ollama/llama3.1:8b`) to keep the
easy task's cost at $0.

## Your job (in `gateway_app.py`)
- `route()` — send the easy task to `EASY_MODEL`, the hard task to `HARD_MODEL`.
- `call_model()` — fall back to `FALLBACK_MODEL` on error/timeout (guard against loops).
- Measure latency + cost across 10 inputs per task and recommend a routing policy.

## Files
- `gateway_app.py` — the skeleton (two tasks + routing TODOs)
