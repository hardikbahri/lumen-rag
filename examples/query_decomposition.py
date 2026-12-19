"""One search vs decomposed search for a three-part customer question."""
import os, sys
from pathlib import Path
from lumen_rag import config, embeddings, store
from lumen_rag.retrieval import decompose, hybrid, rerank

emb = embeddings.get_embedder()
conn = store.connect(); store.init_schema(conn, emb); store.sync(conn, emb, config.corpus_dir())
H = hybrid.Hybrid(conn, emb, config.corpus_dir())
P = rerank.Pipeline(H, rerank.LightReranker([r["text"] for r in H.store.values()]))

msg = ("We're on Pro and keep getting ERR_QUOTA_4022 during our nightly batch job. "
       "Would upgrading to Enterprise fix this, and what would it cost us per month?")
subs = ["What does error ERR_QUOTA_4022 mean and how is it fixed?",
        "What are the burst limits on the Pro and Enterprise plans?",
        "What does the Enterprise plan cost per month?",
        "Are there endpoint-specific limits that apply on every plan?"]
D = decompose.FixedDecomposer(subs)   # fixed sub-questions in place of LLMDecomposer (needs an API key)

head = lambda t: t.splitlines()[0] + "  " + t.splitlines()[1][:60]
for role in ("customer", "agent"):
    print(f"\n================ role = {role} ================")
    print("ONE SEARCH (today):")
    for _, t, _ in P.search(msg, k=3, role=role):
        print("   ", head(t))
    print("DECOMPOSED:")
    found = decompose.retrieve_multi(P, msg, D.decompose(msg)[0], role)
    for q in subs:
        hits = [head(v["text"]) for v in found.values() if q in v["for"]]
        print(f"  Q: {q}")
        for h in hits: print("     ", h)
    print(f"  -> {len(found)} unique chunks go to the generator")
