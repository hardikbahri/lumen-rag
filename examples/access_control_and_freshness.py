"""(1) customers never see internal runbooks, (2) an edited article replaces its old chunk."""
import os, sys, shutil, tempfile
from pathlib import Path
from lumen_rag import config, embeddings, evaluation, store

emb = embeddings.get_embedder()
conn = store.connect()
conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS docs")
store.init_schema(conn, emb)

# work on a copy so the example can edit an article without touching your corpus
work = Path(tempfile.mkdtemp()) / "corpus"
shutil.copytree(Path(config.corpus_dir()), work)
print("initial sync:", store.sync(conn, emb, str(work)))

print("\n--- 1. access control ---")
q = "how do I reset a quota that hit its daily maximum"
for role in ("agent", "customer"):
    _, rows = store.search(conn, emb, q, k=3, role=role)
    print(f"{role:8s}:", [r[1].splitlines()[0] for r in rows])

leaks = []
internal = {r[0] for r in conn.execute("SELECT id FROM chunks WHERE audience='internal'")}
for g in evaluation.load_golden():
    _, rows = store.search(conn, emb, g["q"], k=10, role="customer")
    leaks += [(g["q"], r[0]) for r in rows if r[0] in internal]
print(f"leak test: {len(evaluation.load_golden())} golden questions as customer, internal chunks returned = {len(leaks)}")

print("\n--- 2. freshness: a writer edits the 3.2 rate-limit article ---")
art = work / "help_center" / "rate-limits-v3.2.html"
art.write_text(art.read_text(encoding="utf-8").replace("1,500", "1,800"), encoding="utf-8")
print("sync after edit:", store.sync(conn, emb, str(work)))
_, rows = store.search(conn, emb, "what is the Pro plan rate limit", k=3, role="customer")
print("Pro limit now:", [r[1].splitlines()[1][:60] for r in rows if "Pro" in r[1]])
old = conn.execute("SELECT count(*) FROM chunks WHERE text LIKE '%%1,500 requests/min%%'").fetchone()[0]
print("chunks still containing the old 1,500 text:", old)
print("sync again, nothing changed:", store.sync(conn, emb, str(work)))
