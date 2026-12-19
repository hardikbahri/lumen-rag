"""Retrieval evaluation.

Golden set = questions written by humans (data/golden.jsonl). The right chunk is marked by a
`must_contain` phrase, not a chunk id: ids change whenever the text is edited, phrases survive re-chunking.
A retrieved chunk counts as correct if it contains that phrase.

Metrics (answerable questions only):
  hit@k : share of questions with a correct chunk in the top k (recall@k with one right answer)
  MRR   : mean of 1/rank of the first correct chunk (rank 1 = 1.0, rank 2 = 0.5, miss = 0)
"""
import json
from pathlib import Path

from . import config

K = 5


def load_golden(path=None):
    path = path or config.golden_path()
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def first_hit_rank(texts, phrase):
    for i, t in enumerate(texts, 1):
        if phrase.lower() in t.lower():
            return i
    return None


def evaluate(retrieve, golden, k=K):
    """retrieve(question) -> list of chunk texts, best first."""
    rows = []
    for g in golden:
        if g["must_contain"] is None:
            continue                      # unanswerable: tested for abstention, no recall to measure
        rows.append((g, first_hit_rank(retrieve(g["q"])[:k], g["must_contain"])))
    n = len(rows)
    return {"n": n,
            "hit@1": sum(r == 1 for _, r in rows) / n,
            "hit@3": sum(r is not None and r <= 3 for _, r in rows) / n,
            f"hit@{k}": sum(r is not None for _, r in rows) / n,
            "MRR": sum(1 / r for _, r in rows if r) / n,
            "misses": [(g["q"], r) for g, r in rows if r != 1]}


def show(name, rep, k=K):
    print(f"{name:8s} n={rep['n']}  hit@1={rep['hit@1']:.2f}  hit@3={rep['hit@3']:.2f}  "
          f"hit@{k}={rep[f'hit@{k}']:.2f}  MRR={rep['MRR']:.2f}")
    for q, r in rep["misses"]:
        print(f"           not rank 1 (rank={r}): {q}")


def run_all(conn=None, embedder=None, corpus=None, golden=None, k=K, verbose=True):
    """Score every retriever on the golden set. Returns {name: report}."""
    from .ingest import chunker
    from .retrieval import lexical, hybrid, rerank
    from . import store, embeddings

    corpus = corpus or config.corpus_dir()
    golden = golden or load_golden()
    reports = {}
    chunks, latest = chunker.ingest(corpus)
    reports["lexical"] = evaluate(lambda q: [r["text"] for r in lexical.search(chunks, latest, q, k=k)[1]], golden, k)

    embedder = embedder or embeddings.get_embedder()
    conn = conn or store.connect()
    store.init_schema(conn, embedder)
    store.sync(conn, embedder, corpus)
    reports["vector"] = evaluate(
        lambda q: [t for _, t, _, _ in store.search(conn, embedder, q, k=k, role="agent")[1]], golden, k)
    H = hybrid.Hybrid(conn, embedder, corpus)
    reports["bm25"] = evaluate(lambda q: [t for _, t, _ in H.search(q, k, "keyword", role="agent")], golden, k)
    reports["hybrid"] = evaluate(lambda q: [t for _, t, _ in H.search(q, k, "hybrid", role="agent")], golden, k)
    P = rerank.Pipeline(H, rerank.LightReranker([r["text"] for r in H.store.values()]))
    reports["rerank"] = evaluate(lambda q: [t for _, t, _ in P.search(q, k, role="agent")], golden, k)
    if verbose:
        for name, rep in reports.items():
            show(name, rep, k)
    return reports
