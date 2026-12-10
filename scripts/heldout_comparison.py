"""Held-out comparison: RAG with a real local model versus plain BM25 search.

The question behind it: does putting a language model on top of retrieval earn
its cost, or would plain keyword search answer the same questions?

Three systems answer the same held-out questions (docs/benchmarks/heldout-questions.json):

1. bm25-passage   BM25 top hit, returned as the whole passage. This is what a
                  plain search box gives you.
2. bm25-sentence  BM25 top hit, cut down to its most on-topic sentence. Still no
                  model, but it returns an answer-sized string.
3. rag            Project 01 as shipped: hybrid retrieval, reranking, the model
                  writes a cited answer, and the citation contract is enforced.

All three use the same chunks and the same refusal rule (the grounding floor
from project 01, unchanged). The RAG pipeline also brings its own hybrid
retrieval and reranking, so this compares complete pipelines; it does not
isolate what retrieval and generation each contribute. Nothing was tuned on
these questions.

Run with a real model (free, offline, needs a local Ollama server):

    ollama pull qwen2.5:3b
    python3 scripts/heldout_comparison.py --model qwen2.5:3b

`--model echo` uses the deterministic EchoLLM stand-in; the tests use it.
Output: docs/benchmarks/heldout-<model>.md and .json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llmkit import EchoLLM  # noqa: E402
from llmkit.providers import LLMProvider, OllamaLLM  # noqa: E402

from projects.p01_rag_pipeline.answer import CitedAnswerer  # noqa: E402
from projects.p01_rag_pipeline.pipeline import RagPipeline, preset  # noqa: E402

BENCH_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "benchmarks")
QUESTIONS_PATH = os.path.join(BENCH_DIR, "heldout-questions.json")
SYSTEMS = ("bm25-passage", "bm25-sentence", "rag")


def load_questions(path: str = QUESTIONS_PATH) -> Dict[str, List[dict]]:
    with open(path) as fh:
        data = json.load(fh)
    return {"answerable": data["answerable"], "unanswerable": data["unanswerable"]}


def p95(values: List[float]) -> float:
    """Nearest-rank 95th percentile: the smallest value with at least 95% at or below it."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def contains_any(text: str, phrases: List[str]) -> bool:
    low = (text or "").lower()
    return any(p.lower() in low for p in phrases)


def _bm25_answer(pipeline: RagPipeline, question: str, mode: str) -> dict:
    """Plain search behind the same refusal gate the RAG pipeline uses."""
    k = pipeline.config.k
    hits = pipeline.retriever.bm25_search(question, k=k)
    grounding = pipeline.answerer.grounding_strength(question, hits)
    if not hits or grounding < pipeline.answerer.grounding_floor:
        return {"refused": True, "text": "", "doc": None, "reason": "below_grounding_floor"}
    top = hits[0].chunk
    text = top.text if mode == "passage" else CitedAnswerer._best_sentence(question, top)
    return {"refused": False, "text": text, "doc": top.doc_id, "reason": "answered"}


def _rag_answer(pipeline: RagPipeline, question: str) -> dict:
    ans = pipeline.ask(question)
    docs = ans.cited_doc_ids
    return {
        "refused": ans.refused,
        "text": "" if ans.refused else ans.text,
        "doc": docs[0] if docs else None,
        "docs": docs,
        "reason": ans.reason,
    }


def run(llm: LLMProvider, questions: Optional[Dict[str, List[dict]]] = None) -> dict:
    questions = questions or load_questions()
    pipeline = RagPipeline.build(config=preset("hybrid+rerank"), llm=llm)
    items = [dict(q, answerable=True) for q in questions["answerable"]] + [
        dict(q, answerable=False) for q in questions["unanswerable"]
    ]

    systems = {}
    for name in SYSTEMS:
        rows = []
        for item in items:
            start = time.perf_counter()
            if name == "rag":
                out = _rag_answer(pipeline, item["q"])
            else:
                out = _bm25_answer(pipeline, item["q"], "passage" if name == "bm25-passage" else "sentence")
            out["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
            out["question"] = item["q"]
            out["answerable"] = item["answerable"]
            if item["answerable"]:
                out["exact"] = (not out["refused"]) and contains_any(out["text"], item["accept"])
                cited = out.get("docs") or ([out["doc"]] if out["doc"] else [])
                out["right_source"] = (not out["refused"]) and any(d in item["docs"] for d in cited)
            else:
                out["kind"] = item["kind"]
            out["words"] = len(out["text"].split())
            rows.append(out)
        systems[name] = {"summary": summarise(rows), "rows": rows}
    return {"systems": systems, "n_answerable": len(questions["answerable"]),
            "n_unanswerable": len(questions["unanswerable"])}


def summarise(rows: List[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    lat = [r["latency_ms"] for r in rows]
    reasons: Dict[str, int] = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return {
        "exact": sum(r["exact"] for r in ans),
        "right_source": sum(r["right_source"] for r in ans),
        "false_refusals": sum(r["refused"] for r in ans),
        "wrong_answers": sum(1 for r in answered if not r["exact"]),
        "unanswerable_refused": sum(r["refused"] for r in una),
        "unanswerable_answered": sum(not r["refused"] for r in una),
        "in_domain_answered": sum(1 for r in una if not r["refused"] and r["kind"] == "in-domain"),
        "fallbacks": sum(1 for r in ans if r["reason"] == "extractive_fallback"),
        "model_declined": sum(1 for r in rows if r["reason"] == "model_declined"),
        "median_words": statistics.median([r["words"] for r in answered]) if answered else 0,
        "p50_ms": round(statistics.median(lat), 2) if lat else 0.0,
        "p95_ms": round(p95(lat), 2),
        "reasons": reasons,
    }


def report(results: dict) -> str:
    m = results["model"]
    s = {k: v["summary"] for k, v in results["systems"].items()}
    na, nu = results["n_answerable"], results["n_unanswerable"]
    n_in = sum(1 for r in results["systems"]["rag"]["rows"] if not r["answerable"] and r["kind"] == "in-domain")

    def pct(a, b):
        return f"{a}/{b} ({100.0 * a / b:.0f}%)" if b else "n/a"

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(s[k]) for k in SYSTEMS) + " |"

    rag_label = f"RAG, {m}"
    lines = [
        f"# Held-out comparison: RAG with `{m}` vs plain BM25 search",
        "",
        f"Run {results['run_at']} on {results['machine']}. Reproduce with "
        f"`python3 scripts/heldout_comparison.py --model {m}`. Questions: "
        "[`heldout-questions.json`](heldout-questions.json). Raw rows: "
        f"[`{results['json_name']}`]({results['json_name']}).",
        "",
        f"{na} answerable questions and {nu} unanswerable ones ({n_in} in-domain but not in the corpus, "
        f"{nu - n_in} off-topic). They were written after the pipeline, its prompt and its refusal floor were "
        "frozen, and none of them repeats a development question. All three systems use the same chunks and the "
        "same refusal rule. The RAG pipeline also uses its own hybrid retrieval and reranking, so this compares "
        "complete pipelines; it does not isolate what retrieval and generation each contribute.",
        "",
        f"| Metric | BM25, whole passage | BM25, best sentence | {rag_label} |",
        "| :--- | ---: | ---: | ---: |",
        row("Answer contains the exact fact", lambda x: pct(x["exact"], na)),
        row("Answer cites or comes from the right document", lambda x: pct(x["right_source"], na)),
        row("Answerable questions refused (false refusals)", lambda x: f"{x['false_refusals']}/{na}"),
        row("Answered, but without the fact", lambda x: f"{x['wrong_answers']}/{na}"),
        row("Unanswerable questions refused", lambda x: f"{x['unanswerable_refused']}/{nu}"),
        row("Unanswerable in-domain questions answered anyway", lambda x: f"{x['in_domain_answered']}/{n_in}"),
        f"| Model answer replaced by a cited extract (fallback) | n/a | n/a | {s['rag']['fallbacks']}/{na} |",
        row("Median answer length", lambda x: f"{x['median_words']:g} words"),
        row("Latency per question, p50", lambda x: f"{x['p50_ms']:.1f} ms"),
        row("Latency per question, p95", lambda x: f"{x['p95_ms']:.1f} ms"),
        "",
    ]
    lines += findings(results)
    lines += [
        "",
        "## How to read this",
        "",
        "- \"Exact fact\" is a case-insensitive substring check against phrases that appear verbatim in the "
        "source document. A correct paraphrase counts as a miss, so the model column is a floor.",
        "- A whole passage contains its fact by construction whenever retrieval finds the right document. "
        "That column measures retrieval, and its answers are several times longer than the others.",
        "- The refusal rule is the same for all three. Unanswerable questions that pass it are answered by "
        "both BM25 systems no matter what; only the model can still decline them.",
        "- Latency is end to end per question on one laptop (retrieval plus answer). BM25 runs in-process; "
        "the model runs through a local Ollama server.",
        "",
        "## Limits",
        "",
        f"- {na + nu} questions over a 20-document fictional corpus. Treat the numbers as a careful smoke test, "
        "not a leaderboard result.",
        "- One small model (3B parameters, 4-bit). A larger model would score differently.",
        "- I wrote the questions myself. They avoid the development set's wording, but they are not "
        "independent user traffic.",
        "- Temperature is 0, but local inference is not bit-for-bit deterministic, so a re-run can differ slightly.",
    ]
    lines += ["", "## Every question", "", f"| Question | BM25 passage | BM25 sentence | {rag_label} |", "| :--- | :---: | :---: | :--- |"]
    rows = {k: results["systems"][k]["rows"] for k in SYSTEMS}
    for i, r in enumerate(rows["rag"]):
        def mark(x):
            if x["answerable"]:
                return "refused" if x["refused"] else ("ok" if x["exact"] else "miss")
            return "refused" if x["refused"] else "answered"
        rag_cell = mark(r) + ("" if r["reason"] in ("answered", "below_grounding_floor") else f" ({r['reason']})")
        lines.append(f"| {r['question']} | {mark(rows['bm25-passage'][i])} | {mark(rows['bm25-sentence'][i])} | {rag_cell} |")
    return "\n".join(lines) + "\n"


def findings(results: dict) -> List[str]:
    s = {k: v["summary"] for k, v in results["systems"].items()}
    rows = results["systems"]["rag"]["rows"]
    na, nu = results["n_answerable"], results["n_unanswerable"]
    rag, sent, psg = s["rag"], s["bm25-sentence"], s["bm25-passage"]
    exact_fallback = sum(1 for r in rows if r["answerable"] and r.get("exact") and r["reason"] == "extractive_fallback")
    declined_ans = sum(1 for r in rows if r["answerable"] and r["reason"] == "model_declined")
    declined_una = sum(1 for r in rows if not r["answerable"] and r["reason"] == "model_declined")
    declined_una_in = sum(1 for r in rows if not r["answerable"] and r["reason"] == "model_declined"
                          and r.get("kind") == "in-domain")
    gate_una = sum(1 for r in rows if not r["answerable"] and r["reason"] == "below_grounding_floor")
    all_rows = [results["systems"][k]["rows"] for k in SYSTEMS]
    shared_gate = sum(
        1 for i, r in enumerate(rows)
        if r["answerable"] and all(sys_rows[i]["reason"] == "below_grounding_floor" for sys_rows in all_rows)
    )
    if declined_una and declined_una == declined_una_in:
        declined_text = f"declined the other {declined_una}, all in-domain questions the corpus does not answer."
    else:
        declined_text = f"declined the other {declined_una} ({declined_una_in} in-domain)."
    return [
        "## What it shows",
        "",
        f"- Exact fact: {rag['exact']}/{na} for the RAG pipeline, {sent['exact']}/{na} for the best BM25 sentence, "
        f"and {psg['exact']}/{na} for the whole BM25 passage, which is {psg['median_words']:g} words long at the "
        f"median against {rag['median_words']:g} for RAG.",
        f"- Of the {rag['exact']} RAG hits, {rag['exact'] - exact_fallback} were written by the model and "
        f"{exact_fallback} came from the cited-extract fallback after the model left out the citation marker. "
        f"The model broke the citation contract on {rag['fallbacks']}/{na} answerable questions; the fallback "
        "kept every shipped answer cited, but those answers are a quoted sentence, not generated text.",
        f"- Right document: {rag['right_source']}/{na} for RAG (hybrid retrieval plus reranking) against "
        f"{psg['right_source']}/{na} for BM25 alone. RAG retrieval found the right document more often, but this run cannot say how much of "
        "the gain comes from retrieval and how much from generation.",
        f"- Unanswerable questions: RAG refused {rag['unanswerable_refused']}/{nu}, plain search "
        f"{psg['unanswerable_refused']}/{nu}. The refusal gate stopped {gate_una}; the model {declined_text} "
        f"The same caution cost {plural(declined_ans, 'answerable question')} that BM25 got right.",
        f"- Cost: RAG takes {rag['p50_ms'] / 1000:.1f} s per question at p50 and {rag['p95_ms'] / 1000:.1f} s at p95 "
        f"on this laptop; BM25 takes under {max(psg['p95_ms'], sent['p95_ms']):.1f} ms.",
        f"- Shared misses: {shared_gate} answerable questions were refused by the gate for all three systems "
        "because their wording shares too few terms with the document. That is the next thing to fix, and it is a "
        "retrieval problem, not a model problem.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen2.5:3b", help="an Ollama model name, or 'echo'")
    parser.add_argument("--render-only", action="store_true", help="rebuild the report from the saved JSON")
    args = parser.parse_args()
    slug = args.model.replace(":", "-").replace("/", "-")
    json_name = f"heldout-{slug}.json"
    json_path = os.path.join(BENCH_DIR, json_name)

    if args.render_only:
        with open(json_path) as fh:
            results = json.load(fh)
    else:
        if args.model == "echo":
            llm: LLMProvider = EchoLLM()
        else:
            llm = OllamaLLM(model=args.model, timeout=300.0)
            llm.complete([{"role": "user", "content": "Reply with the word ok."}])  # warm up, fail fast
        results = run(llm)
        results.update({
            "model": args.model,
            "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "machine": f"{platform.system()} {platform.machine()}",
            "json_name": json_name,
        })
        with open(json_path, "w") as fh:
            json.dump(results, fh, indent=2)
    md = report(results)
    with open(os.path.join(BENCH_DIR, f"heldout-{slug}.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
