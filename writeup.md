# Week 10 — Gateway, Routing & Cost

Everything below was run locally through LiteLLM (1.108.30) against Ollama models on my
laptop. Raw data: [`results/runs.csv`](results/runs.csv) (every call: model, latency,
tokens, cost, correctness, output excerpt), [`results/summary.md`](results/summary.md),
[`results/fallback_demo.txt`](results/fallback_demo.txt),
[`results/prompt_variant.txt`](results/prompt_variant.txt). Reproduce with
`python benchmark.py` (and `benchmark.py fallback` / `benchmark.py variant`).

## 1. Routing + fallback config

All model calls go through one choke point, `call_model_meta()` in `gateway_app.py`.

| Role | Env var | Model used | Rule |
|---|---|---|---|
| Easy (sentiment) | `EASY_MODEL` | `ollama_chat/gemma3:4b` | `route("easy", …)` |
| Hard (bug explanation) | `HARD_MODEL` | `ollama_chat/gemma3:12b` | `route("hard", …)` |
| Fallback | `FALLBACK_MODEL` | `ollama_chat/llama3.1:8b` (different model family) | any exception/timeout from the primary |
| Timeout | `GATEWAY_TIMEOUT` | 120 s | per primary call; fallback always gets the full 120 s |

- **Routing** is task-aware: a static `ROUTES` map; an unknown task raises `ValueError` before any model is called.
- **Fallback** is tried **once**. If the fallback also fails, or if the primary *is* the fallback model, the gateway raises `GatewayError` instead of retrying — so there is no loop. The error from the primary is kept on the result (`fell_back=True`, `errors=[…]`) and logged.
- **Keys:** none are needed for local models. Hosted models only need the env vars changed (e.g. `EASY_MODEL=gpt-4.1-mini`, `OPENAI_API_KEY` in the environment); LiteLLM reads keys from env, `.env` is git-ignored, nothing secret is committed.
- **Tests:** `test_gateway.py` (7 tests, `litellm.completion` mocked) covers easy→easy model, hard→hard model, unknown task, one fallback on failure, `GatewayError` without looping when the fallback also fails, no retry when the primary is the fallback, and the fallback's own timeout.

**Fallback, demonstrated for real** (`results/fallback_demo.txt`):

| Forced failure | Primary error | Answered by | Total time |
|---|---|---|---|
| Primary model doesn't exist (`does-not-exist:1b`) | `NotFoundError` from Ollama | `llama3.1:8b`, "Positive." | 0.31 s |
| Primary timeout set to 1 ms (`gemma3:12b`) | `litellm.Timeout` | `llama3.1:8b`, "Positive." | 1.02 s |

My first version passed the caller's 1 ms timeout to the fallback as well, so the demo
raised `GatewayError` — both calls timed out. That was a real design bug: a tight budget on
the primary shouldn't starve the backup. I fixed it (fallback uses `GATEWAY_TIMEOUT`) and
added a test for it.

## 2. Results — 10 inputs per task (20 routed runs) + baseline

Each model was warmed up once first (not counted). Temperature 0. Quality was scored
automatically: sentiment against a hand label (10 inputs: 4 positive, 3 negative,
3 neutral); bug explanations by a keyword check for the actual bug (so "10/10" is a
keyword score, not a graded review). I spot-checked the saved excerpts (first 160 chars
in `runs.csv`): 9 of 10 visibly name the right bug; the `avg` one starts with a code block,
so the excerpt alone doesn't show it — only the keyword check does.

| Route | Model | n | Correct | Mean latency | p50 | Max | Avg tokens in/out | Actual cost | Projected hosted cost / request |
|---|---|---|---|---|---|---|---|---|---|
| **easy** (sentiment) | `gemma3:4b` | 10 | 7/10 | 1.87 s | 2.15 s | 2.17 s | 32 / 2 | **$0** (local) | $0.0000158 (as `gpt-4.1-mini`) |
| **hard** (bug explain) | `gemma3:12b` | 10 | 10/10 | 52.76 s | 50.45 s | 102.34 s | 41 / 449 | **$0** (local) | $0.0036766 (as `gpt-4.1`) |
| baseline: easy on strong model | `gemma3:12b` | 10 | 9/10 | 3.91 s | 3.66 s | 4.98 s | 32 / 2 | $0 (local) | $0.0000800 (as `gpt-4.1`) |

**Cost — honestly:** the actual cost of every run was **$0**, because all models were
local. LiteLLM's price map has no Ollama prices. To compare against hosted APIs, I priced
the *measured* token counts with LiteLLM's built-in list prices for a cheap/strong pair
from one provider: `gpt-4.1-mini` ($0.40 / $1.60 per 1M input/output tokens) and `gpt-4.1`
($2 / $8). These are projections, not bills. Hosted models would also tokenize and answer
a bit differently.

**Caveats:**
- **Latency.** In the main run, each routed easy call was followed by a baseline call on the 12B model. Ollama kept swapping the two models in and out of memory, which inflates the easy route's 1.87 s. In the separate prompt-variant run (one model only, see below), `gemma3:4b` answered in **0.17–0.23 s** after the first call. Treat 1.87 s as a worst case on a shared local box.
- **Size.** Ten inputs per task is small; one miss = 10 percentage points.

**Quality finding.** The small model's 3 misses were the 3 *neutral* reviews: it called
plain statements of fact "Positive". The 12B baseline missed 1 of the 3. So the cheap route
had a real quality gap. Next I made the prompt more specific ("use neutral when it only
states facts with no opinion; reply with exactly one word") and re-ran the same 10 inputs
on `gemma3:4b`. It scored **10/10** (`results/prompt_variant.txt`) with about 55 input tokens
instead of 32. Caveat: I wrote that prompt after seeing the failures on these same inputs,
so it needs a fresh held-out set before I'd trust 10/10.

## 3. Recommended routing policy and projected savings

**Policy**
1. **Sentiment (easy) → small model** (`gemma3:4b` locally / `gpt-4.1-mini` hosted), with the explicit-neutral prompt. The answer is a single label, so the cheap route is checkable: if the reply isn't one of the three labels, escalate that one request to the strong model.
2. **Bug explanation (hard) → strong model** (`gemma3:12b` / `gpt-4.1`). It passed 10/10 keyword checks and this task is where quality matters. Don't downgrade it to save money.
3. **Fallback → a different model family** (`llama3.1:8b`), tried once, with its own full timeout. For hosted setups, the fallback should be on a different provider so one outage doesn't take down both.
4. Log model, latency, tokens and cost on every call (the gateway already does). Re-run the benchmark whenever a model or prompt changes.

**Projected savings vs "always use the strong model".** These use hosted list prices and
the measured tokens:

| Traffic mix (easy : hard) | Always strong, per 1k requests | Routed, per 1k requests | Saving |
|---|---|---|---|
| 50 : 50 (this benchmark) | $1.88 | $1.85 | **1.5 %** |
| 90 : 10 | $0.44 | $0.39 | **11 %** |
| 99 : 1 | $0.116 | $0.062 | **47 %** |

Per easy request, routing is about **69 % cheaper**: $0.000025 instead of $0.000080, even
with the longer prompt. But the overall saving is small unless easy traffic dominates. The
reason: one bug explanation (about 449 output tokens on `gpt-4.1`) costs as much as about
**46** strong-model sentiment calls. So with a 50/50 mix, routing the easy task saves almost
nothing. The bigger lever on cost is the *hard route's output length*, for example capping
`max_tokens` or asking for a short explanation plus fix.

Locally the money is $0 either way; the win is **latency and capacity**. The warm 4B model
answers sentiment in about 0.2 s. The 12B model took 3.9 s even for a one-word answer, so
routing frees the big model for the hard task.

## 4. What I learned

When every call goes through one gateway function, the gateway becomes the place to make
team-wide decisions: which model, what timeout, what fallback, and what gets logged. The
calling code never changes, and swapping local for hosted models was purely an env-var
change. Measuring changed my intuition. I expected routing the easy task to be the big
saving, but the numbers show cost is dominated by the hard task's output tokens, so the
savings depend on traffic mix and not just per-call prices. A cheap model can also hide a
quality gap (here: neutral reviews), and that only shows up if routing comes with an
evaluation set. The fallback needs its own tests and a real failure demo: mine had a
timeout bug that only appeared when I actually forced a timeout.
