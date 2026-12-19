"""Hybrid + rerank quality gate and query decomposition. Needs Postgres.
The gate thresholds are set for the local fallback embedder; re-baseline them when the embedder changes."""
from lumen_rag import config, evaluation
from lumen_rag.retrieval import decompose, hybrid, rerank


def test_quality_gate(conn, embedder):
    reports = evaluation.run_all(conn=conn, embedder=embedder, verbose=False)
    assert reports["rerank"]["hit@3"] >= 0.9
    assert reports["rerank"]["MRR"] >= reports["hybrid"]["MRR"]


def test_decomposition_finds_the_condition_a_single_search_misses(conn, embedder):
    from lumen_rag import store
    store.sync(conn, embedder, config.corpus_dir())
    H = hybrid.Hybrid(conn, embedder, config.corpus_dir())
    P = rerank.Pipeline(H, rerank.LightReranker([r["text"] for r in H.store.values()]))
    msg = ("We're on Pro and keep getting ERR_QUOTA_4022 during our nightly batch job. "
           "Would upgrading to Enterprise fix this, and what would it cost us per month?")
    single = [t for _, t, _ in P.search(msg, k=3, role="agent")]
    subs = ["What are the burst limits on the Pro and Enterprise plans?",
            "Are there endpoint-specific limits that apply on every plan?"]
    found = decompose.retrieve_multi(P, msg, subs, role="agent")
    assert not any("/export" in t for t in single)
    assert any("/export" in v["text"] for v in found.values())
    assert any("Plan: Enterprise" in v["text"] for v in found.values())


def test_llm_decomposer_falls_back_to_the_original_message():
    d = decompose.LLMDecomposer(base="http://127.0.0.1:9")   # nothing listens there
    subs, clarify = d.decompose("what is the Pro limit")
    assert subs == ["what is the Pro limit"] and clarify is None
