# Held-out comparison: RAG with `qwen2.5:3b` vs plain BM25 search

Run 2026-12-10 19:22 UTC on Darwin arm64. Reproduce with `python3 scripts/heldout_comparison.py --model qwen2.5:3b`. Questions: [`heldout-questions.json`](heldout-questions.json). Raw rows: [`heldout-qwen2.5-3b.json`](heldout-qwen2.5-3b.json).

34 answerable questions and 10 unanswerable ones (5 in-domain but not in the corpus, 5 off-topic). They were written after the pipeline, its prompt and its refusal floor were frozen, and none of them repeats a development question. All three systems use the same chunks and the same refusal rule. The RAG pipeline also uses its own hybrid retrieval and reranking, so this compares complete pipelines; it does not isolate what retrieval and generation each contribute.

| Metric | BM25, whole passage | BM25, best sentence | RAG, qwen2.5:3b |
| :--- | ---: | ---: | ---: |
| Answer contains the exact fact | 25/34 (74%) | 22/34 (65%) | 27/34 (79%) |
| Answer cites or comes from the right document | 25/34 (74%) | 25/34 (74%) | 29/34 (85%) |
| Answerable questions refused (false refusals) | 5/34 | 5/34 | 5/34 |
| Answered, but without the fact | 4/34 | 7/34 | 2/34 |
| Unanswerable questions refused | 7/10 | 7/10 | 10/10 |
| Unanswerable in-domain questions answered anyway | 3/5 | 3/5 | 0/5 |
| Model answer replaced by a cited extract (fallback) | n/a | n/a | 12/34 |
| Median answer length | 50 words | 15 words | 15 words |
| Latency per question, p50 | 0.2 ms | 0.2 ms | 1416.3 ms |
| Latency per question, p95 | 0.4 ms | 0.3 ms | 8708.6 ms |

## What it shows

- Exact fact: 27/34 for the RAG pipeline, 22/34 for the best BM25 sentence, and 25/34 for the whole BM25 passage, which is 50 words long at the median against 15 for RAG.
- Of the 27 RAG hits, 17 were written by the model and 10 came from the cited-extract fallback after the model left out the citation marker. The model broke the citation contract on 12/34 answerable questions; the fallback kept every shipped answer cited, but those answers are a quoted sentence, not generated text.
- Right document: 29/34 for RAG (hybrid retrieval plus reranking) against 25/34 for BM25 alone. RAG retrieval found the right document more often, but this run cannot say how much of the gain comes from retrieval and how much from generation.
- Unanswerable questions: RAG refused 10/10, plain search 7/10. The refusal gate stopped 7; the model declined the other 3, all in-domain questions the corpus does not answer. The same caution cost 2 answerable questions that BM25 got right.
- Cost: RAG takes 1.4 s per question at p50 and 8.7 s at p95 on this laptop; BM25 takes under 0.4 ms.
- Shared misses: 3 answerable questions were refused by the gate for all three systems because their wording shares too few terms with the document. That is the next thing to fix, and it is a retrieval problem, not a model problem.

## How to read this

- "Exact fact" is a case-insensitive substring check against phrases that appear verbatim in the source document. A correct paraphrase counts as a miss, so the model column is a floor.
- A whole passage contains its fact by construction whenever retrieval finds the right document. That column measures retrieval, and its answers are several times longer than the others.
- The refusal rule is the same for all three. Unanswerable questions that pass it are answered by both BM25 systems no matter what; only the model can still decline them.
- Latency is end to end per question on one laptop (retrieval plus answer). BM25 runs in-process; the model runs through a local Ollama server.

## Limits

- 44 questions over a 20-document fictional corpus. Treat the numbers as a careful smoke test, not a leaderboard result.
- One small model (3B parameters, 4-bit). A larger model would score differently.
- I wrote the questions myself. They avoid the development set's wording, but they are not independent user traffic.
- Temperature is 0, but local inference is not bit-for-bit deterministic, so a re-run can differ slightly.

## Every question

| Question | BM25 passage | BM25 sentence | RAG, qwen2.5:3b |
| :--- | :---: | :---: | :--- |
| How long do the old and new tokens both work during a rotation? | ok | ok | ok (extractive_fallback) |
| How quickly does revoking a token take effect? | ok | ok | ok |
| How long before my API key stops working? | refused | refused | refused |
| Can I add a new scope to a token I already have? | ok | ok | refused (model_declined) |
| How many times can I see a token's value? | miss | miss | ok |
| Does creating more tokens give my workspace more request capacity? | ok | ok | refused (model_declined) |
| What sustained request limit can Enterprise customers ask for? | ok | ok | ok |
| Which errors should a client retry with backoff? | ok | miss | ok |
| What should I give support so they can trace a failed call? | ok | ok | ok |
| Which regions does Meridian run in? | miss | miss | ok |
| How out of date can a cross-region read be? | ok | ok | ok |
| If I pick eu-west, can my data end up in another region? | ok | miss | miss (extractive_fallback) |
| When does Meridian bill customers? | refused | refused | ok (extractive_fallback) |
| What unit is usage metered in? | ok | ok | ok |
| If a charge on my card fails, what happens next? | refused | refused | refused |
| How many compute-seconds come with the Starter plan? | ok | ok | ok (extractive_fallback) |
| Which plan includes single sign-on? | ok | ok | ok |
| What is the largest SLA credit I can get in a month? | miss | miss | ok (extractive_fallback) |
| How long do I have to claim an SLA credit? | miss | miss | ok |
| For how long are failed webhook deliveries retried? | ok | ok | ok (extractive_fallback) |
| What should a webhook consumer deduplicate on? | refused | refused | ok (extractive_fallback) |
| Which languages have official SDKs? | ok | ok | ok |
| Is the Ruby SDK covered by the SLA? | ok | ok | ok |
| Why is offset pagination not supported? | ok | ok | ok (extractive_fallback) |
| What happens if I reuse an idempotency key with a different body? | ok | ok | ok (extractive_fallback) |
| How long are audit events kept on Enterprise? | ok | ok | ok |
| Does turning on SSO switch off password logins? | ok | ok | ok |
| Who is allowed to change billing details? | ok | ok | ok |
| What happens to a log line bigger than 64 KB? | ok | ok | ok (extractive_fallback) |
| How long can a scheduled maintenance window last? | ok | miss | miss (extractive_fallback) |
| How fast is the on-call engineer paged for a severity 1 incident? | ok | ok | ok |
| How long until backups of a deleted workspace are wiped? | ok | ok | ok (extractive_fallback) |
| How long is a data export download link valid? | ok | ok | ok |
| Can the support team look at my workspace data? | refused | refused | refused |
| How much does the Growth plan cost per month? | answered | answered | refused (model_declined) |
| What is the maximum webhook payload size? | refused | refused | refused |
| Does Meridian support SCIM user provisioning? | answered | answered | refused (model_declined) |
| What phone number do I call for Meridian support? | answered | answered | refused (model_declined) |
| Which encryption algorithm protects data at rest? | refused | refused | refused |
| Who painted the Mona Lisa? | refused | refused | refused |
| What is the speed of light in a vacuum? | refused | refused | refused |
| What is the largest ocean on Earth? | refused | refused | refused |
| How many players are on a cricket team? | refused | refused | refused |
| What language is spoken in Brazil? | refused | refused | refused |
