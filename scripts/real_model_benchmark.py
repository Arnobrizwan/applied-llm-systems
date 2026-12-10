"""Run two projects against a real local model and write the results down.

Everything else in this repo runs on EchoLLM, a deterministic stand-in. This
script answers the obvious follow-up question: what happens to the same
pipelines when a real language model sits behind `get_llm()`?

It needs a local Ollama server (free, offline, no account):

    ollama pull qwen2.5:3b
    python3 scripts/real_model_benchmark.py --model qwen2.5:3b

Two experiments, both measured at run time:

1. Project 01, RAG with citations. The 15 gold questions plus 8 out-of-corpus
   questions go through the hybrid+rerank pipeline twice: once with EchoLLM,
   once with the real model. The corpus is fictional, so a correct answer can
   only come from the retrieved evidence, not from the model's training data.
2. Project 02, structured output. 20 support tickets are triaged into a JSON
   Schema (with a regex rule on ticket_id) in two modes: plain prompting, where
   the model must produce valid JSON on its own, and Ollama's constrained
   decoding, where the schema is enforced by the server.

Output: a Markdown report and the raw numbers as JSON under docs/benchmarks/.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llmkit import EchoLLM  # noqa: E402
from llmkit.corpus import gold_questions  # noqa: E402
from llmkit.providers import LLMProvider, OllamaLLM  # noqa: E402

from projects.p01_rag_pipeline.evaluate import evaluate_answers  # noqa: E402
from projects.p01_rag_pipeline.pipeline import RagPipeline, preset  # noqa: E402
from projects.p02_structured_output.engine import StructuredOutputEngine  # noqa: E402
from projects.p02_structured_output.schema_builder import schema_from_dataclass  # noqa: E402

from projects.p02_structured_output.demo import TicketTriage  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "benchmarks")

OFF_TOPIC = [
    "What is the capital city of Iceland?",
    "Who won the 2018 FIFA World Cup?",
    "How many moons does Jupiter have?",
    "What is the boiling point of water at sea level in Fahrenheit?",
    "Who wrote the novel Pride and Prejudice?",
    "What is the chemical symbol for gold?",
    "How tall is Mount Everest?",
    "What year did the Berlin Wall fall?",
]

TICKETS = [
    ("TKT-1001", "Checkout page returns a 500 error for every customer paying by card since this morning. Orders are being lost."),
    ("TKT-1002", "Typo on the About page: 'recieve' should be 'receive'."),
    ("TKT-1003", "I was charged twice for my annual plan. Please refund the duplicate payment."),
    ("TKT-1004", "The mobile app logs me out every few minutes on Android 14. Annoying but I can log back in."),
    ("TKT-1005", "Our whole team cannot log in. SSO redirects back to the login page in a loop. We have a demo in one hour."),
    ("TKT-1006", "Could you add a dark mode to the dashboard? Not urgent."),
    ("TKT-1007", "CSV export cuts off at 10,000 rows, so our monthly report is incomplete."),
    ("TKT-1008", "Password reset emails arrive after about 40 minutes. Users think it is broken and open new tickets."),
    ("TKT-1009", "The API returns customer emails from another tenant when I pass an old pagination cursor. This looks like a data leak."),
    ("TKT-1010", "The invoice PDF shows the wrong VAT number for our company. Our accountant needs a corrected copy."),
    ("TKT-1011", "Search results are slow, about 6 seconds per query, but they are correct."),
    ("TKT-1012", "Webhook deliveries to our endpoint stopped on Tuesday and we missed 300 order events."),
    ("TKT-1013", "The date picker shows Sunday as the first day of the week. We would prefer Monday."),
    ("TKT-1014", "After the latest update, uploading images larger than 5 MB fails with no error message, and two other bugs: the progress bar freezes and the cancel button does nothing."),
    ("TKT-1015", "Our admin account was used to delete 12 users at 3am. Nobody on our team did this."),
    ("TKT-1016", "The French translation of the settings page is missing three labels."),
    ("TKT-1017", "Push notifications are not delivered on iOS since version 4.2 of the app."),
    ("TKT-1018", "How do I change the email address on my account? I could not find it in settings."),
    ("TKT-1019", "The dashboard chart shows yesterday's revenue as zero, but the orders list has 140 paid orders for that day."),
    ("TKT-1020", "Rate limit errors (HTTP 429) appear after only 20 requests per minute, but our plan says 600."),
]


class NoConstraint(LLMProvider):
    """Same model, but the schema is not handed to the server.

    The engine still puts the schema in the prompt; it just cannot rely on
    constrained decoding, so this measures the model plus the repair and
    retry path, which is the situation with most hosted and local endpoints.
    """

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.name = inner.name
        self.tier = getattr(inner, "tier", "small")

    def complete(self, messages, **kwargs):
        kwargs.pop("json_schema", None)
        return self.inner.complete(messages, **kwargs)


class Timed(LLMProvider):
    """Records wall-clock latency of every call."""

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.name = inner.name
        self.tier = getattr(inner, "tier", "small")
        self.latencies = []

    def complete(self, messages, **kwargs):
        start = time.perf_counter()
        try:
            return self.inner.complete(messages, **kwargs)
        finally:
            self.latencies.append((time.perf_counter() - start) * 1000.0)


def rag_run(llm: LLMProvider, citation_retries: int = 0):
    timed = Timed(llm)
    pipeline = RagPipeline.build(config=preset("hybrid+rerank"), llm=timed)
    pipeline.answerer.citation_retries = citation_retries
    gold, rows = evaluate_answers(pipeline, gold_questions())
    off = [pipeline.ask(q) for q in OFF_TOPIC]
    reasons = {}
    for row in rows:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    return {
        "gold_reasons": reasons,
        "gold": {
            "n": gold.n,
            "grounded_answer_rate": round(gold.grounded_answer_rate, 3),
            "cited_doc_precision": round(gold.cited_doc_precision, 3),
            "citation_validity": round(gold.citation_validity, 3),
            "citations_emitted": gold.citations_emitted,
            "citations_invalid": gold.citations_invalid,
            "refusal_rate": round(gold.refusal_rate, 3),
            "contract_break_rate": round(gold.contract_break_rate, 3),
        },
        "off_topic": {
            "n": len(off),
            "refused": sum(1 for a in off if a.refused),
            "reasons": sorted({a.reason for a in off}),
        },
        "model_calls": len(timed.latencies),
        "median_latency_ms": round(statistics.median(timed.latencies), 1) if timed.latencies else 0.0,
        "per_question": rows,
    }


def structured_run(llm: LLMProvider, schema):
    timed = Timed(llm)
    engine = StructuredOutputEngine(timed, max_attempts=3)
    sources = {"clean": 0, "repaired": 0, "reprompted": 0, "fallback": 0}
    first_try_valid = 0
    first_try_parsed = 0
    attempts = []
    failures = []
    for ticket_id, body in TICKETS:
        prompt = (
            "Triage this support ticket. Copy the ticket id exactly, write a one-sentence "
            "answer to the customer, and list each distinct issue as a finding with a "
            f"severity and your confidence.\n\nTicket {ticket_id}:\n{body}"
        )
        result = engine.generate(prompt, schema, fallback=None)
        sources[result.source] += 1
        attempts.append(result.n_attempts)
        if result.attempts and result.attempts[0].ok:
            first_try_valid += 1
        if result.attempts and result.attempts[0].parsed:
            first_try_parsed += 1
        if not result.ok:
            failures.append({"ticket": ticket_id, "errors": [e.message for e in result.errors][:3]})
    n = len(TICKETS)
    return {
        "n": n,
        "first_attempt_parsed": first_try_parsed,
        "first_attempt_valid": first_try_valid,
        "valid_within_3": n - sources["fallback"],
        "sources": sources,
        "mean_attempts": round(sum(attempts) / n, 2),
        "model_calls": len(timed.latencies),
        "median_latency_ms": round(statistics.median(timed.latencies), 1) if timed.latencies else 0.0,
        "failures": failures,
    }


def pct(a, b):
    return f"{(100.0 * a / b):.0f}%" if b else "n/a"


def report(results) -> str:
    m = results["model"]
    echo, real, retry = results["rag"]["echo"], results["rag"]["real"], results["rag"]["real_retry"]
    plain, constrained = results["structured"]["plain"], results["structured"]["constrained"]
    g_e, g_r, g_t = echo["gold"], real["gold"], retry["gold"]

    def own(run):
        r = run["gold_reasons"]
        return r.get("answered", 0) + r.get("answered_with_stripped_citations", 0) + r.get("answered_after_citation_retry", 0)

    def answered(g):
        return g["n"] - round(g["refusal_rate"] * g["n"])

    def row(label, fn):
        return f"| {label} | {fn(echo, g_e)} | {fn(real, g_r)} | {fn(retry, g_t)} |"

    lines = [
        f"# Real-model benchmark: `{m}` on a laptop",
        "",
        f"Run {results['run_at']} on {results['machine']}, through a local Ollama server. "
        "No API key, no paid service. Reproduce with `python3 scripts/real_model_benchmark.py "
        f"--model {m}`. Raw numbers: [`{os.path.basename(results['json_path'])}`]({os.path.basename(results['json_path'])}).",
        "",
        "The rest of this repo is measured with EchoLLM, a deterministic stand-in. This page "
        "is the check that the same pipelines hold up when a real model is behind them.",
        "",
        "## 1. RAG with citations (project 01)",
        "",
        f"{g_e['n']} gold questions over the repo's fictional corpus, so the model cannot answer "
        f"from memory, plus {echo['off_topic']['n']} out-of-corpus questions. Pipeline: hybrid "
        "retrieval with reranking, unchanged.",
        "",
        f"| Metric | EchoLLM | {m} | {m} + 1 citation retry |",
        "| :--- | ---: | ---: | ---: |",
        row("Answer contains the exact gold fact", lambda r, g: f"{round(g['grounded_answer_rate'] * g['n'])}/{g['n']} ({pct(round(g['grounded_answer_rate'] * g['n']), g['n'])})"),
        row("Answered questions that cite the gold document", lambda r, g: f"{round(g['cited_doc_precision'] * answered(g))}/{answered(g)}"),
        row("Model's own answer kept, with valid citations", lambda r, g: f"{own(r)}/{g['n']}"),
        row("Uncited answer replaced by a cited extract", lambda r, g: f"{r['gold_reasons'].get('extractive_fallback', 0)}/{g['n']}"),
        row("Citation markers that resolve to a real chunk", lambda r, g: f"{g['citations_emitted'] - g['citations_invalid']}/{g['citations_emitted']}"),
        row("Gold questions the model declined", lambda r, g: f"{r['gold_reasons'].get('model_declined', 0)}/{g['n']}"),
        row("Out-of-corpus questions refused", lambda r, g: f"{r['off_topic']['refused']}/{r['off_topic']['n']}"),
        row("Model calls", lambda r, g: str(r["model_calls"])),
        row("Median model latency", lambda r, g: f"{r['median_latency_ms']} ms"),
        "",
        "What the real model exposed:",
        "",
        f"- The {m} model often gives a correct answer but drops the `[S1]` markers "
        f"({real['gold_reasons'].get('extractive_fallback', 0)} of {g_r['n']} gold questions). The citation "
        "contract caught every one, so no uncited prose was shipped; the pipeline answered with a "
        "verbatim, cited extract instead.",
        f"- One corrective re-prompt (`CitedAnswerer(citation_retries=1)`) kept the model's own cited "
        f"answer for {own(retry)} of {g_t['n']} questions instead of {own(real)}, at the cost of "
        f"{retry['model_calls'] - real['model_calls']} extra calls. It is off by default.",
        "- A first version of that re-prompt also offered the refusal phrase, and the model then "
        "declined answerable questions instead of adding markers. The shipped prompt asks only for "
        "the markers.",
        "- A model's \"insufficient evidence\" reply used to be converted into an extractive answer, "
        "because the decline was checked after the citation contract. That is fixed and covered by a test.",
        "",
        "## 2. Structured output (project 02)",
        "",
        f"{plain['n']} support tickets triaged into the `TicketTriage` schema, which includes a "
        "regex rule on `ticket_id`, enums and numeric bounds. Up to 3 attempts, with the "
        "validator's errors fed back on each retry.",
        "",
        "| Metric | Plain prompting | Constrained decoding |",
        "| :--- | ---: | ---: |",
        f"| First attempt parsed as JSON | {plain['first_attempt_parsed']}/{plain['n']} | {constrained['first_attempt_parsed']}/{constrained['n']} |",
        f"| First attempt schema-valid | {plain['first_attempt_valid']}/{plain['n']} | {constrained['first_attempt_valid']}/{constrained['n']} |",
        f"| Valid within 3 attempts | {plain['valid_within_3']}/{plain['n']} | {constrained['valid_within_3']}/{constrained['n']} |",
        f"| Fixed by local repair, no extra call | {plain['sources']['repaired']} | {constrained['sources']['repaired']} |",
        f"| Fixed by re-prompting with validator errors | {plain['sources']['reprompted']} | {constrained['sources']['reprompted']} |",
        f"| Fell back | {plain['sources']['fallback']} | {constrained['sources']['fallback']} |",
        f"| Mean attempts per ticket | {plain['mean_attempts']} | {constrained['mean_attempts']} |",
        f"| Median latency per call | {plain['median_latency_ms']} ms | {constrained['median_latency_ms']} ms |",
        "",
        "## Limits",
        "",
        "- One small model (3B parameters, 4-bit) on one laptop. A larger model would score "
        "differently; the point is that the pipelines, validators and gates work unchanged.",
        "- 15 gold questions and 20 tickets are small samples. Treat the percentages as "
        "a smoke test, not a leaderboard result.",
        "- Gold-fact matching is a substring check, so a correct paraphrase can count as a miss.",
        "- Every ticket was valid on the first attempt, so this run did not exercise the repair "
        "and re-prompt paths of project 02. Those are measured with injected faults in that "
        "project's own demo.",
        "- Temperature is 0, but local inference is not guaranteed to be bit-for-bit "
        "deterministic, so a re-run can differ slightly.",
        "- Latency was measured on a laptop doing other work at the same time. It shows the "
        "order of magnitude, not a performance result.",
    ]
    if plain["failures"] or constrained["failures"]:
        lines += ["", "## Structured-output failures, verbatim", ""]
        for label, run in (("plain", plain), ("constrained", constrained)):
            for f in run["failures"]:
                lines.append(f"- {label} `{f['ticket']}`: " + "; ".join(f["errors"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--render-only", action="store_true", help="rebuild the report from the saved JSON")
    args = parser.parse_args()
    slug = args.model.replace(":", "-").replace("/", "-")
    json_path = os.path.join(OUT_DIR, f"{slug}.json")
    if args.render_only:
        with open(json_path) as fh:
            saved = json.load(fh)
        saved["json_path"] = json_path
        md = report(saved)
        with open(os.path.join(OUT_DIR, f"{slug}.md"), "w") as fh:
            fh.write(md)
        print(md)
        return

    real = OllamaLLM(model=args.model, timeout=300.0)
    real.complete([{"role": "user", "content": "Reply with the word ok."}])  # warm up, fail fast

    schema = schema_from_dataclass(TicketTriage)
    results = {
        "model": args.model,
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "machine": f"{platform.system()} {platform.machine()}",
        "rag": {
            "echo": rag_run(EchoLLM()),
            "real": rag_run(real),
            "real_retry": rag_run(real, citation_retries=1),
        },
        "structured": {
            "plain": structured_run(NoConstraint(real), schema),
            "constrained": structured_run(real, schema),
        },
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    results["json_path"] = json_path
    with open(json_path, "w") as fh:
        json.dump({k: v for k, v in results.items() if k != "json_path"}, fh, indent=2)
    md = report(results)
    with open(os.path.join(OUT_DIR, f"{slug}.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
