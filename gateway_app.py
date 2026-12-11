"""AI-Native Teams — gateway + routing for Week 10.

Two LLM tasks of different difficulty, both routed through ONE gateway function
(`call_model`) via LiteLLM, so models can be swapped, routed, logged and given a
fallback in one place.

Routing (task-aware):
    easy  (sentiment)        -> EASY_MODEL      small, fast local model
    hard  (bug explanation)  -> HARD_MODEL      larger local model
    any primary failure      -> FALLBACK_MODEL  (tried at most once per request)

All three are configurable through environment variables, so no model ids or keys live
in code. Hosted models work the same way (e.g. EASY_MODEL=gpt-4o-mini with
OPENAI_API_KEY in the environment) — keys are read by LiteLLM from the env and are
never committed.

Setup:
    pip install -r requirements.txt
    ollama pull gemma3:4b && ollama pull gemma3:12b && ollama pull llama3.1:8b
Run:
    python gateway_app.py              # one demo call per task
    python benchmark.py                # 10 inputs per task + baseline -> results/
"""

import os
import time
from dataclasses import dataclass, field

import litellm

EASY_MODEL = os.environ.get("EASY_MODEL", "ollama_chat/gemma3:4b")  # cheap/fast
HARD_MODEL = os.environ.get("HARD_MODEL", "ollama_chat/gemma3:12b")  # stronger
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "ollama_chat/llama3.1:8b")
TIMEOUT_S = float(os.environ.get("GATEWAY_TIMEOUT", "120"))

ROUTES = {"easy": EASY_MODEL, "hard": HARD_MODEL}


class GatewayError(RuntimeError):
    """Raised when the primary model and the fallback both fail."""


@dataclass
class CallResult:
    text: str
    model: str  # the model that actually answered
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float  # LiteLLM's cost estimate; 0.0 for local Ollama models
    fell_back: bool = False
    errors: list[str] = field(default_factory=list)


def _complete(model: str, prompt: str, timeout: float) -> CallResult:
    started = time.perf_counter()
    resp = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        timeout=timeout,
        temperature=0,
    )
    latency = time.perf_counter() - started
    usage = resp.get("usage") or {}
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # noqa: BLE001 - models missing from LiteLLM's price map
        cost = 0.0
    return CallResult(
        text=resp["choices"][0]["message"]["content"].strip(),
        model=model,
        latency_s=latency,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cost_usd=cost,
    )


def call_model_meta(model: str, prompt: str, timeout: float = TIMEOUT_S) -> CallResult:
    """Single choke point for all model calls, with metadata.

    `timeout` bounds the primary call only; the fallback always gets the full TIMEOUT_S
    (a tight primary budget shouldn't also starve the backup).
    On any error or timeout from `model`, retries ONCE on FALLBACK_MODEL. The fallback
    is never retried, and if `model` already is the fallback there is no second try,
    so a failing fallback can't loop.
    """
    try:
        return _complete(model, prompt, timeout)
    except Exception as exc:  # noqa: BLE001
        first_error = f"{model}: {type(exc).__name__}: {str(exc)[:200]}"
        if model == FALLBACK_MODEL:
            raise GatewayError(first_error) from exc
        print(f"[gateway] primary failed -> falling back to {FALLBACK_MODEL} ({first_error})")
        try:
            result = _complete(FALLBACK_MODEL, prompt, TIMEOUT_S)
        except Exception as exc2:  # noqa: BLE001
            second = f"{FALLBACK_MODEL}: {type(exc2).__name__}: {str(exc2)[:200]}"
            raise GatewayError(f"{first_error}; fallback {second}") from exc2
        result.fell_back = True
        result.errors.append(first_error)
        return result


def call_model(model: str, prompt: str) -> str:
    """Starter-compatible wrapper: text only."""
    return call_model_meta(model, prompt).text


def route_meta(task: str, prompt: str) -> CallResult:
    """Pick EASY_MODEL for the easy task and HARD_MODEL for the hard task."""
    if task not in ROUTES:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(ROUTES)}")
    result = call_model_meta(ROUTES[task], prompt)
    print(
        f"[{task}] model={result.model} latency={result.latency_s:.2f}s "
        f"tokens={result.prompt_tokens}+{result.completion_tokens} "
        f"cost=${result.cost_usd:.6f}{' (fallback)' if result.fell_back else ''}"
    )
    return result


def route(task: str, prompt: str) -> str:
    return route_meta(task, prompt).text


# --- The two tasks -----------------------------------------------------------------
SENTIMENT_PROMPT = "Reply with one word (positive/negative/neutral): {review}"
BUG_PROMPT = "Explain the bug in this code and suggest a fix:\n{code}"


def classify_sentiment(review: str) -> str:  # EASY
    return route("easy", SENTIMENT_PROMPT.format(review=review))


def explain_bug(code: str) -> str:  # HARD
    return route("hard", BUG_PROMPT.format(code=code))


if __name__ == "__main__":
    print(classify_sentiment("This product totally changed my morning routine!"))
    print(explain_bug("def avg(xs): return sum(xs) / len(xs)  # crashes on []"))
