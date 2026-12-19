"""Postgres + pgvector store. Chunks are stored once with the list of versions they apply to;
"latest" is looked up per document at query time so publishing a new version never rewrites old rows."""
import psycopg
from pgvector.psycopg import register_vector
from .ingest import chunker
from . import config
import numpy as np


def connect(dsn=None):
    dsn = dsn or config.dsn()
    conn = psycopg.connect(dsn, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn, embedder):
    conn.execute("CREATE TABLE IF NOT EXISTS docs (doc_id text PRIMARY KEY, latest_version text NOT NULL)")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS chunks (
        id text PRIMARY KEY, doc_id text NOT NULL REFERENCES docs(doc_id), path text, kind text,
        text text NOT NULL, versions text[] NOT NULL, source text,
        embedding_model text NOT NULL, embedding vector({embedder.dim}))""")
    # default 'internal' = deny by default: a row with no label is never shown to customers
    conn.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS audience text NOT NULL DEFAULT 'internal'")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_versions ON chunks USING gin (versions)")
    bad = conn.execute("SELECT count(*) FROM chunks WHERE embedding_model <> %s", (embedder.name,)).fetchone()[0]
    if bad:
        raise RuntimeError(f"{bad} chunks were embedded with a different model; vectors from different "
                           f"models are not comparable, so re-embed everything before switching to {embedder.name}")


def sync(conn, embedder, corpus_dir):
    """Idempotent, incremental sync of the index with the corpus as it is right now.
    - new or edited text -> new chunk id (content hash) -> embedded
    - unchanged text     -> only its versions / audience are refreshed, never re-embedded
    - text that no longer exists in the source -> DELETED (otherwise edited articles keep serving old text)
    Runs in one transaction, under an advisory lock so two scheduled runs can't overlap."""
    store, latest = chunker.ingest(corpus_dir)
    known = {r[0] for r in conn.execute("SELECT id FROM chunks")}
    new = [c for c in store.values() if c["id"] not in known]
    vecs = embedder.embed([c["text"] for c in new]) if new else []   # slow network call stays outside the transaction
    with conn.transaction():
        if not conn.execute("SELECT pg_try_advisory_xact_lock(4021)").fetchone()[0]:
            return {"skipped": "another sync is running"}
        stats = _apply(conn, embedder, store, latest, known, new, vecs)
    return stats


def _apply(conn, embedder, store, latest, known, new, vecs):
    for doc_id, v in latest.items():
        conn.execute("INSERT INTO docs VALUES (%s,%s) ON CONFLICT (doc_id) DO UPDATE SET latest_version=EXCLUDED.latest_version",
                     (doc_id, v))
    known = {r[0] for r in conn.execute("SELECT id FROM chunks")}
    new = [c for c in store.values() if c["id"] not in known]
    vecs = embedder.embed([c["text"] for c in new]) if new else []
    for c, v in zip(new, vecs):
        conn.execute("INSERT INTO chunks (id,doc_id,path,kind,text,versions,source,embedding_model,embedding,audience) "
                     "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                     (c["id"], c["doc_id"], c["path"], c["kind"], c["text"], c["versions"], c["source"],
                      embedder.name, np.array(v, dtype=np.float32), c["audience"]))
    for c in store.values():
        if c["id"] in known:
            conn.execute("UPDATE chunks SET versions=%s, audience=%s WHERE id=%s", (c["versions"], c["audience"], c["id"]))
    stale = known - set(store)
    if stale:
        conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (list(stale),))
    conn.execute("DELETE FROM docs WHERE doc_id <> ALL(%s)", (list(latest),))
    if new or stale:   # content changed -> cached answers may be built on old text
        if conn.execute("SELECT to_regclass('index_rev')").fetchone()[0]:
            from . import cache; cache.bump_rev(conn)
    return {"chunks_total": len(store), "newly_embedded": len(new), "deleted_stale": len(stale)}


def search(conn, embedder, question, k=3, role="customer"):
    """role comes from the authenticated session, never from the question text.
    The audience filter is in the SQL, so internal chunks never reach ranking, the LLM or the user."""
    ver = chunker.detect_version(question)
    qv = np.array(embedder.embed([chunker.VERSION_RE.sub(" ", question)])[0], dtype=np.float32)
    if ver:   # explicit version in the question
        where, args = "%s = ANY(c.versions)", [ver]
    else:     # otherwise the latest version of each document
        where, args = "d.latest_version = ANY(c.versions)", []
    if role != "agent":                       # anything that isn't a verified agent is treated as a customer
        where += " AND c.audience = 'public'"
    rows = conn.execute(
        f"""SELECT c.id, c.text, c.versions, 1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c JOIN docs d USING (doc_id)
            WHERE {where} ORDER BY c.embedding <=> %s::vector LIMIT %s""",
        [qv, *args, qv, k]).fetchall()
    return ver, rows
