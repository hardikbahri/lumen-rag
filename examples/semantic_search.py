"""Load the sample corpus into Postgres+pgvector and run semantic searches.
Uses the hosted embedder when OPENAI_API_KEY is set, otherwise the local fallback embedder."""
import os, sys
from pathlib import Path
from lumen_rag import config, embeddings, store

emb = embeddings.get_embedder()
print("embedder:", emb.name)
conn = store.connect()
conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS docs")
store.init_schema(conn, emb)
print("first sync :", store.sync(conn, emb, config.corpus_dir()))
print("second sync:", store.sync(conn, emb, config.corpus_dir()), "(nothing changed, nothing re-embedded)")
for q in ["my customer keeps getting kicked out when they call the API too fast",
          "what is the Pro plan rate limit on 3.1",
          "what is the Pro plan rate limit",
          "how do I reset a quota that hit its daily maximum",
          "can I get a refund"]:
    ver, rows = store.search(conn, emb, q, k=2, role="agent")
    print(f"\nQ: {q}   [version filter: {ver or 'latest'}]")
    for id_, text, vs, score in rows:
        print(f"  {score:.2f} {vs} {text.splitlines()[0]} | {text.splitlines()[1][:70]}")
