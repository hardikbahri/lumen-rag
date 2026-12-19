"""Semantic answer cache.
A near-repeat question ("Pro plan limit?" vs "what's the Pro rate limit") reuses a stored answer instead of
calling the LLM again. Three guards make it safe:
  1. similarity threshold on the question embeddings
  2. exact match on the KEY: role + version + entities (plan names, error codes). Similarity alone confuses
     "Pro rate limit" with "Free rate limit" (0.84 vs 0.90 for a true repeat with the local embedder).
  3. invalidation: each entry stores the index revision it was built on; any sync that changes content bumps
     the revision, so answers built from old text are never served. Coarse but always correct.
Never cache answers that depend on a specific customer's account.
"""
import re
import numpy as np
from .ingest import chunker

THRESHOLD = 0.88
CODE_RE = re.compile(r"\bERR_[A-Z]+_\d+\b", re.I)

def init(conn, embedder):
    conn.execute("CREATE TABLE IF NOT EXISTS index_rev (id int PRIMARY KEY, rev int NOT NULL)")
    conn.execute("INSERT INTO index_rev VALUES (1, 0) ON CONFLICT DO NOTHING")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS answer_cache (
        id serial PRIMARY KEY, question text, key text NOT NULL, rev int NOT NULL,
        embedding vector({embedder.dim}), answer text NOT NULL, chunk_ids text[], hits int DEFAULT 0)""")
    conn.execute("CREATE INDEX IF NOT EXISTS answer_cache_key ON answer_cache (key, rev)")

def current_rev(conn):
    return conn.execute("SELECT rev FROM index_rev WHERE id=1").fetchone()[0]

def bump_rev(conn):
    conn.execute("UPDATE index_rev SET rev = rev + 1 WHERE id=1")
    conn.execute("DELETE FROM answer_cache WHERE rev < (SELECT rev FROM index_rev WHERE id=1)")

def plan_names(conn):
    rows = conn.execute("SELECT text FROM chunks WHERE text LIKE '%%Plan: %%'").fetchall()
    return {m.lower() for (t,) in rows for m in re.findall(r"Plan: (\w+)", t)}

def cache_key(conn, question, role):
    q = question.lower()
    words = set(re.findall(r"[a-z]+", q))
    plans = sorted(words & plan_names(conn))
    codes = sorted({c.upper() for c in CODE_RE.findall(question)})
    ver = chunker.detect_version(question) or "latest"
    return f"role={role}|ver={ver}|plans={','.join(plans)}|codes={','.join(codes)}"

def lookup(conn, embedder, question, role):
    key = cache_key(conn, question, role)
    qv = np.array(embedder.embed([question])[0], dtype=np.float32)
    row = conn.execute("""SELECT id, question, answer, 1 - (embedding <=> %s::vector) AS sim
                          FROM answer_cache WHERE key = %s AND rev = %s
                          ORDER BY embedding <=> %s::vector LIMIT 1""",
                       (qv, key, current_rev(conn), qv)).fetchone()
    if row and row[3] >= THRESHOLD:
        conn.execute("UPDATE answer_cache SET hits = hits + 1 WHERE id = %s", (row[0],))
        return {"hit": True, "answer": row[2], "matched": row[1], "sim": round(row[3], 3), "key": key}
    return {"hit": False, "key": key, "qv": qv, "best_sim": round(row[3], 3) if row else None}

def save(conn, question, miss, answer, chunk_ids):
    conn.execute("INSERT INTO answer_cache (question, key, rev, embedding, answer, chunk_ids) VALUES (%s,%s,%s,%s,%s,%s)",
                 (question, miss["key"], current_rev(conn), miss["qv"], answer, chunk_ids))

def answer(conn, embedder, question, role, generate):
    """generate(question, role) -> (answer_text, chunk_ids). Only called on a cache miss."""
    m = lookup(conn, embedder, question, role)
    if m["hit"]:
        return m["answer"], m
    text, ids = generate(question, role)
    save(conn, question, m, text, ids)
    return text, m
