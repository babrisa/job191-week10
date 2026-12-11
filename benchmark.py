"""Benchmark the routing policy: 10 inputs per task through the gateway, plus baselines.

Writes results/runs.csv, results/summary.md and results/fallback_demo.txt.

Runs:
  routed   easy x10 -> EASY_MODEL        hard x10 -> HARD_MODEL       (the policy)
  baseline easy x10 -> HARD_MODEL        ("always use the strong model")
  fallback 2 forced failures (missing model, 1 ms timeout) -> FALLBACK_MODEL

Quality is scored automatically: sentiment against a label; bug explanations by whether
the answer names the actual bug (keyword check; excerpts spot-checked, see writeup).
Local Ollama cost is $0. To make the policy comparable to hosted APIs, each call's measured
token counts are also priced at LiteLLM's bundled list prices for a hosted pair
(PROJ_CHEAP / PROJ_STRONG).
"""

import csv
import os
import re
import statistics
import time
from pathlib import Path

import litellm

import gateway_app as gw

OUT = Path(__file__).with_name("results")
PROJ_CHEAP, PROJ_STRONG = "gpt-4.1-mini", "gpt-4.1"

SENTIMENT = [
    ("This product totally changed my morning routine!", "positive"),
    ("Arrived broken and support never answered my emails.", "negative"),
    ("It's a phone case. It fits the phone.", "neutral"),
    ("Absolutely love it, bought a second one for my sister.", "positive"),
    ("Worst purchase this year, the battery died in two days.", "negative"),
    ("Delivery was on Tuesday as scheduled.", "neutral"),
    ("Not bad at all, better than I expected for the price.", "positive"),
    ("I wanted to like it, but the app keeps crashing.", "negative"),
    ("The box contains the device, a cable and a manual.", "neutral"),
    ("Five stars, setup took two minutes and it just works.", "positive"),
]

BUGS = [
    ("def avg(xs): return sum(xs) / len(xs)  # crashes on []", r"empty|zero|ZeroDivision"),
    ("def add_item(item, items=[]):\n    items.append(item)\n    return items",
     r"mutable|default|shared"),
    ("for i in range(len(xs)):\n    if xs[i] == target:\n        xs.remove(xs[i])",
     r"modif|remov|index|skip|iterat"),
    ("def is_even(n):\n    return n % 2 == 1", r"odd|== 0|wrong|invert|revers"),
    ("with open('data.txt') as f:\n    pass\nprint(f.read())", r"closed|outside|after"),
    ("total = 0\nfor price in prices:\n    total = price\nprint(total)",
     r"\+=|accumul|overwrit|sum|last"),
    ("if user.age > 18:\n    allow_entry()  # adults are 18 and over", r">=|18|equal|off.by"),
    ("def last(xs):\n    return xs[len(xs)]", r"IndexError|out of range|len\(xs\) - 1|-1"),
    ("import json\ndata = json.loads(open('cfg.json'))", r"file object|read\(|json\.load\b|string"),
    ("x = '5'\ny = 3\nprint(x + y)", r"TypeError|str|int|concaten|convert"),
]


def sentiment_label(text: str) -> str:
    m = re.search(r"\b(positive|negative|neutral)\b", text.lower())
    return m.group(1) if m else "?"


def projected_cost(model: str, r: gw.CallResult) -> float:
    c = litellm.model_cost[model]
    return r.prompt_tokens * c["input_cost_per_token"] + (
        r.completion_tokens * c["output_cost_per_token"]
    )


def run(label, task, model, prompt, check, proj_model):
    r = gw.call_model_meta(model, prompt)
    ok = check(r.text)
    row = {
        "run": label, "task": task, "model": r.model, "latency_s": round(r.latency_s, 3),
        "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
        "cost_usd_actual": round(r.cost_usd, 6),
        "cost_usd_projected": round(projected_cost(proj_model, r), 6),
        "projected_as": proj_model, "correct": ok, "fell_back": r.fell_back,
        "output": r.text.replace("\n", " ")[:160],
    }
    print(f"{label:<9} {task:<5} {r.model:<26} {r.latency_s:6.2f}s ok={ok}")
    return row


def warm(model):
    gw.call_model_meta(model, "Reply with OK.")  # load weights; excluded from results


def main():
    OUT.mkdir(exist_ok=True)
    for m in {gw.EASY_MODEL, gw.HARD_MODEL}:
        warm(m)
    rows = []
    for text, label in SENTIMENT:
        prompt = gw.SENTIMENT_PROMPT.format(review=text)
        check = lambda out, label=label: sentiment_label(out) == label  # noqa: E731
        rows.append(run("routed", "easy", gw.ROUTES["easy"], prompt, check, PROJ_CHEAP))
        rows.append(run("baseline", "easy", gw.HARD_MODEL, prompt, check, PROJ_STRONG))
    for code, pattern in BUGS:
        prompt = gw.BUG_PROMPT.format(code=code)
        check = lambda out, p=pattern: bool(re.search(p, out, re.I))  # noqa: E731
        rows.append(run("routed", "hard", gw.ROUTES["hard"], prompt, check, PROJ_STRONG))

    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stats(sel):
        lat = [r["latency_s"] for r in sel]
        return {
            "n": len(sel), "model": sel[0]["model"], "acc": sum(r["correct"] for r in sel),
            "mean": statistics.mean(lat), "p50": statistics.median(lat), "max": max(lat),
            "tok_in": statistics.mean(r["prompt_tokens"] for r in sel),
            "tok_out": statistics.mean(r["completion_tokens"] for r in sel),
            "actual": sum(r["cost_usd_actual"] for r in sel),
            "proj": sum(r["cost_usd_projected"] for r in sel), "proj_as": sel[0]["projected_as"],
        }

    groups = {
        "routed easy (sentiment)": stats([r for r in rows if r["run"] == "routed" and r["task"] == "easy"]),
        "routed hard (bug explain)": stats([r for r in rows if r["task"] == "hard"]),
        "baseline easy on strong model": stats([r for r in rows if r["run"] == "baseline"]),
    }
    lines = ["| Route | Model | n | Correct | Mean latency | p50 | Max | Avg tokens in/out | Actual cost (total) | Projected hosted cost (total) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in groups.items():
        lines.append(
            f"| {name} | `{s['model']}` | {s['n']} | {s['acc']}/{s['n']} | {s['mean']:.2f}s | "
            f"{s['p50']:.2f}s | {s['max']:.2f}s | {s['tok_in']:.0f} / {s['tok_out']:.0f} | "
            f"${s['actual']:.2f} | ${s['proj']:.6f} (as `{s['proj_as']}`) |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    fallback_demo()


VARIANT_PROMPT = (
    "Classify the sentiment of the review. Use neutral when it only states facts with no "
    "opinion. Reply with exactly one word: positive, negative or neutral.\nReview: {review}"
)


def prompt_variant():
    """Same 10 sentiment inputs on EASY_MODEL with a clearer prompt (results/prompt_variant.txt)."""
    out = []
    for text, label in SENTIMENT:
        r = gw.call_model_meta(gw.EASY_MODEL, VARIANT_PROMPT.format(review=text))
        got = sentiment_label(r.text)
        out.append(f"{got == label!s:<5} want={label:<8} got={got:<8} {r.latency_s:.2f}s "
                   f"tok={r.prompt_tokens}+{r.completion_tokens}  {text}")
    acc = sum(line.startswith("True") for line in out)
    out.append(f"accuracy {acc}/{len(SENTIMENT)} on {gw.EASY_MODEL}")
    (OUT / "prompt_variant.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def fallback_demo():
    """Force two primary failures and show the single fallback (results/fallback_demo.txt)."""
    demo = []
    for desc, model, timeout in [
        ("primary model does not exist", "ollama_chat/does-not-exist:1b", 30),
        ("primary times out (1 ms)", gw.HARD_MODEL, 0.001),
    ]:
        t0 = time.perf_counter()
        r = gw.call_model_meta(model, "Reply with one word: positive or negative? 'great'",
                               timeout=timeout)
        demo.append(f"{desc}: requested={model} answered_by={r.model} fell_back={r.fell_back} "
                    f"total={time.perf_counter() - t0:.2f}s output={r.text[:40]!r}\n"
                    f"  primary error: {r.errors[0][:160] if r.errors else '-'}")
    (OUT / "fallback_demo.txt").write_text("\n".join(demo) + "\n")
    print("\n".join(demo))


if __name__ == "__main__":
    import sys

    os.environ.setdefault("LITELLM_LOG", "ERROR")
    {"fallback": fallback_demo, "variant": prompt_variant}.get(
        (sys.argv[1:] or [""])[0], main
    )()
