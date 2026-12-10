"""The held-out comparison stays honest: valid questions, a runnable script, a stable report."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import heldout_comparison as hc  # noqa: E402
from llmkit import EchoLLM  # noqa: E402
from llmkit.corpus import GOLD, by_id  # noqa: E402


def test_every_accept_phrase_is_in_a_listed_document():
    questions = hc.load_questions()
    docs = by_id()
    for item in questions["answerable"]:
        assert item["docs"], item["q"]
        assert any(any(a in docs[d].text for a in item["accept"]) for d in item["docs"]), item["q"]


def test_heldout_questions_do_not_repeat_development_questions():
    questions = hc.load_questions()
    gold = {g[0].strip().lower() for g in GOLD}
    asked = [q["q"].strip().lower() for q in questions["answerable"] + questions["unanswerable"]]
    assert not gold & set(asked)
    assert len(asked) == len(set(asked))


def test_unanswerable_questions_are_labelled():
    for item in hc.load_questions()["unanswerable"]:
        assert item["kind"] in {"in-domain", "off-topic"}


def test_run_and_report_with_echo_model():
    results = hc.run(EchoLLM())
    results.update(model="echo", run_at="test", machine="test", json_name="heldout-echo.json")
    for name in hc.SYSTEMS:
        summary = results["systems"][name]["summary"]
        n = results["n_answerable"]
        assert summary["exact"] + summary["false_refusals"] + summary["wrong_answers"] == n
    # Both BM25 variants share retrieval, so they find the same documents.
    assert (results["systems"]["bm25-passage"]["summary"]["right_source"]
            == results["systems"]["bm25-sentence"]["summary"]["right_source"])
    text = hc.report(results)
    assert "| Metric | BM25, whole passage | BM25, best sentence | RAG, echo |" in text
    assert text.count("\n| ") >= 10 + len(results["systems"]["rag"]["rows"])


def test_committed_qwen_results_match_their_report():
    path = os.path.join(ROOT, "docs", "benchmarks", "heldout-qwen2.5-3b.json")
    with open(path) as fh:
        saved = json.load(fh)
    with open(path[:-5] + ".md") as fh:
        assert fh.read() == hc.report(saved)


def test_p95_nearest_rank():
    assert hc.p95([]) == 0.0
    assert hc.p95(list(range(1, 21))) == 19
    assert hc.p95([5.0]) == 5.0
