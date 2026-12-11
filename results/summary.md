| Route | Model | n | Correct | Mean latency | p50 | Max | Avg tokens in/out | Actual cost (total) | Projected hosted cost (total) |
|---|---|---|---|---|---|---|---|---|---|
| routed easy (sentiment) | `ollama_chat/gemma3:4b` | 10 | 7/10 | 1.87s | 2.15s | 2.17s | 32 / 2 | $0.00 | $0.000158 (as `gpt-4.1-mini`) |
| routed hard (bug explain) | `ollama_chat/gemma3:12b` | 10 | 10/10 | 52.76s | 50.45s | 102.34s | 41 / 449 | $0.00 | $0.036766 (as `gpt-4.1`) |
| baseline easy on strong model | `ollama_chat/gemma3:12b` | 10 | 9/10 | 3.91s | 3.66s | 4.98s | 32 / 2 | $0.00 | $0.000800 (as `gpt-4.1`) |
