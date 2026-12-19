"""Semantic cache in action. The LLM is faked (counts calls); the cache logic is real."""
import os, sys, shutil, tempfile, time
from pathlib import Path
from lumen_rag import cache, config, embeddings, store

emb = embeddings.get_embedder()
conn = store.connect()
conn.execute("DROP TABLE IF EXISTS answer_cache; DROP TABLE IF EXISTS index_rev; DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS docs")
store.init_schema(conn, emb); cache.init(conn, emb)
work = Path(tempfile.mkdtemp()) / "corpus"; shutil.copytree(Path(config.corpus_dir()), work)
store.sync(conn, emb, str(work))

llm_calls = 0
def fake_generate(q, role):
    """Placeholder for retrieval + LLM generation: answers with the top chunk's first content line."""
    global llm_calls; llm_calls += 1
    time.sleep(0.5)                                   # pretend generation is slow
    _, rows = store.search(conn, emb, q, k=1, role=role)
    return rows[0][1].splitlines()[1][:80], [rows[0][0]]

def ask(q, role="customer"):
    t = time.perf_counter()
    text, m = cache.answer(conn, emb, q, role, fake_generate)
    ms = (time.perf_counter() - t) * 1000
    tag = f"HIT  sim={m['sim']} (matched '{m['matched']}')" if m["hit"] else f"MISS best_sim={m['best_sim']}"
    print(f"{ms:6.0f} ms  {tag}\n          Q: {q}\n          A: {text}\n          key: {m['key']}")

print("--- near-repeats ---")
ask("what's the Pro rate limit")
ask("Pro plan limit?")
print("\n--- similar wording, different question: must MISS ---")
ask("what's the Free rate limit")
ask("what's the Pro rate limit on 3.1")
ask("what's the Pro rate limit", role="agent")
print("\n--- writer edits the 3.2 article, sync runs ---")
art = work / "help_center" / "rate-limits-v3.2.html"
art.write_text(art.read_text(encoding="utf-8").replace("1,500", "1,800"), encoding="utf-8")
print("sync:", store.sync(conn, emb, str(work)))
ask("Pro plan limit?")
print(f"\nLLM calls: {llm_calls} for 6 questions")
