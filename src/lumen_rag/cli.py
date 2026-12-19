"""Command line: `lumen chunk | sync | eval`."""
import argparse, json, time
from pathlib import Path

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lumen", description="Lumen RAG support copilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk", help="chunk the corpus and write chunks.jsonl")
    c.add_argument("--corpus", default=None); c.add_argument("--out", default="chunks.jsonl")
    s = sub.add_parser("sync", help="incremental sync of the corpus into Postgres (safe to schedule)")
    s.add_argument("--corpus", default=None)
    sub.add_parser("eval", help="score all retrievers on the golden set")
    a = ap.parse_args(argv)

    if a.cmd == "chunk":
        from .ingest import chunker
        chunks, latest = chunker.ingest(a.corpus or config.corpus_dir())
        Path(a.out).write_text("\n".join(json.dumps(r) for r in chunks.values()), encoding="utf-8")
        print(f"{len(chunks)} unique chunks -> {a.out}; latest versions: {latest}")
    elif a.cmd == "sync":
        from . import store, embeddings
        emb = embeddings.get_embedder()
        conn = store.connect(); store.init_schema(conn, emb)
        t = time.perf_counter()
        stats = store.sync(conn, emb, a.corpus or config.corpus_dir())
        stats["seconds"] = round(time.perf_counter() - t, 2)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(stats))
    elif a.cmd == "eval":
        from . import evaluation
        evaluation.run_all()


if __name__ == "__main__":
    main()
