# Real-model benchmark: `qwen2.5:3b` on a laptop

Run 2026-12-10 13:54 UTC on Darwin arm64, through a local Ollama server. No API key, no paid service. Reproduce with `python3 scripts/real_model_benchmark.py --model qwen2.5:3b`. Raw numbers: [`qwen2.5-3b.json`](qwen2.5-3b.json).

The rest of this repo is measured with EchoLLM, a deterministic stand-in. This page is the check that the same pipelines hold up when a real model is behind them.

## 1. RAG with citations (project 01)

15 gold questions over the repo's fictional corpus, so the model cannot answer from memory, plus 8 out-of-corpus questions. Pipeline: hybrid retrieval with reranking, unchanged.

| Metric | EchoLLM | qwen2.5:3b | qwen2.5:3b + 1 citation retry |
| :--- | ---: | ---: | ---: |
| Answer contains the exact gold fact | 7/15 (47%) | 11/15 (73%) | 11/15 (73%) |
| Answered questions that cite the gold document | 13/15 | 13/13 | 13/13 |
| Model's own answer kept, with valid citations | 12/15 | 6/15 | 12/15 |
| Uncited answer replaced by a cited extract | 3/15 | 7/15 | 1/15 |
| Citation markers that resolve to a real chunk | 27/27 | 13/13 | 13/13 |
| Gold questions the model declined | 0/15 | 2/15 | 2/15 |
| Out-of-corpus questions refused | 8/8 | 8/8 | 8/8 |
| Model calls | 15 | 15 | 22 |
| Median model latency | 0.6 ms | 3296.5 ms | 2955.0 ms |

What the real model exposed:

- The qwen2.5:3b model often gives a correct answer but drops the `[S1]` markers (7 of 15 gold questions). The citation contract caught every one, so no uncited prose was shipped; the pipeline answered with a verbatim, cited extract instead.
- One corrective re-prompt (`CitedAnswerer(citation_retries=1)`) kept the model's own cited answer for 12 of 15 questions instead of 6, at the cost of 7 extra calls. It is off by default.
- A first version of that re-prompt also offered the refusal phrase, and the model then declined answerable questions instead of adding markers. The shipped prompt asks only for the markers.
- A model's "insufficient evidence" reply used to be converted into an extractive answer, because the decline was checked after the citation contract. That is fixed and covered by a test.

## 2. Structured output (project 02)

20 support tickets triaged into the `TicketTriage` schema, which includes a regex rule on `ticket_id`, enums and numeric bounds. Up to 3 attempts, with the validator's errors fed back on each retry.

| Metric | Plain prompting | Constrained decoding |
| :--- | ---: | ---: |
| First attempt parsed as JSON | 20/20 | 20/20 |
| First attempt schema-valid | 20/20 | 20/20 |
| Valid within 3 attempts | 20/20 | 20/20 |
| Fixed by local repair, no extra call | 0 | 0 |
| Fixed by re-prompting with validator errors | 0 | 0 |
| Fell back | 0 | 0 |
| Mean attempts per ticket | 1.0 | 1.0 |
| Median latency per call | 12446.6 ms | 15759.0 ms |

## Limits

- One small model (3B parameters, 4-bit) on one laptop. A larger model would score differently; the point is that the pipelines, validators and gates work unchanged.
- 15 gold questions and 20 tickets are small samples. Treat the percentages as a smoke test, not a leaderboard result.
- Gold-fact matching is a substring check, so a correct paraphrase can count as a miss.
- Every ticket was valid on the first attempt, so this run did not exercise the repair and re-prompt paths of project 02. Those are measured with injected faults in that project's own demo.
- Temperature is 0, but local inference is not guaranteed to be bit-for-bit deterministic, so a re-run can differ slightly.
- Latency was measured on a laptop doing other work at the same time. It shows the order of magnitude, not a performance result.
