"""Structure-aware chunking, table rows as sentences, one stored copy per identical text."""
from lumen_rag import config
from lumen_rag.ingest import chunker
from lumen_rag.retrieval import lexical

chunks, latest = chunker.ingest(config.corpus_dir())
print(f"{len(chunks)} unique chunks; latest version per document: {latest}\n")
for c in list(chunks.values())[:4]:
    print(f"{c['id']}  versions={c['versions']}  audience={c['audience']}\n  {c['text'][:110]!r}\n")
for q in ["What is the Pro plan rate limit on 3.1?", "What is the Pro plan rate limit?", "Pro limit on 3.0?"]:
    ver, hits = lexical.search(chunks, latest, q, k=1)
    print(f"Q: {q}  [version: {ver or 'latest'}]\n  -> {hits[0]['text'].splitlines()[1][:80] if hits else 'no result'}")
