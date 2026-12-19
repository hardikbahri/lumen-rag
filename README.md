# lumen-rag

A retrieval-augmented generation (RAG) backend for a customer-support copilot that answers from versioned product docs, keeps internal runbooks away from customers, and stays fresh as the docs change.

Support knowledge bases are hard to search well: the same article exists in several product versions with small differences, answers sit inside tables, customers describe symptoms while docs use error codes, and some documents are for the support team only. `lumen-rag` handles each of these explicitly. It ships with a sample corpus for **Lumen Cloud**, a fictional API platform: public help-center articles in two versions plus internal runbooks.

Design decisions, alternatives and trade-offs are in [docs/design.md](docs/design.md).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest and sync (scheduled)"]
        A[HTML and Markdown docs] --> B[Parse: drop nav, keep headings]
        B --> C[Chunk by section; table rows as sentences]
        C --> D[Hash text: one copy per identical chunk, list of versions]
        D --> E[Audience label: public or internal, default deny]
        E --> F[Diff with index: embed new, delete stale, in one transaction]
    end
    F --> DB[(Postgres + pgvector<br/>HNSW index)]

    subgraph Query["Query path"]
        Q[Question + role from login] --> K{Semantic cache}
        K -- hit --> R[Answer]
        K -- miss --> S[Decompose multi-part questions]
        S --> V[Version detection]
        V --> H1[BM25 leg]
        V --> H2[Vector leg]
        H1 --> RRF[Reciprocal Rank Fusion]
        H2 --> RRF
        RRF --> RR[Rerank top 10 to top 3]
        RR --> G[Generation with citations]
        G --> R
    end
    DB --> H2
```

Version and audience filters are applied inside both retrieval legs, before ranking. Internal chunks therefore never reach the reranker, the LLM or the customer.

## Features

| Challenge | Solution | Code |
|---|---|---|
| 4,000 near-duplicate, versioned articles with tables and code blocks | Structure-aware chunking, table rows as self-contained sentences, one stored chunk per identical text with its list of versions, version detection in the question | `ingest/chunker.py` |
| Keyword search fails on customer wording | Embeddings in Postgres + pgvector (HNSW), version filter in SQL, guard against mixing embedding models | `embeddings.py`, `store.py` |
| "Is retrieval good, and did a change make it worse?" | Golden question set labelled by phrase, not chunk id; hit@k and MRR | `evaluation.py`, `data/golden.jsonl` |
| Half the queries are exact error codes, half are vague descriptions | Hybrid BM25 + vector search fused with Reciprocal Rank Fusion | `retrieval/hybrid.py` |
| The right chunk lands just outside the top 3 that the UI and the LLM see | Retrieve 10, rerank, keep 3 (cross-encoder, with a dependency-free fallback) | `retrieval/rerank.py` |
| Follow-up questions, vague wording, wrong-version answers | Query rewriting and answer verification (planned, see [design.md](docs/design.md)) | — |
| Customers must not see internal runbooks; content changes daily | Audience labels with default deny, role-based filter in SQL, incremental transactional sync that deletes stale chunks | `store.py`, `scripts/sync_job.py` |
| LLM cost and latency at high volume, with many near-repeat questions | Semantic cache keyed on role, version, plan and error code, invalidated on content change | `cache.py` |
| Multi-part questions spread across several documents | Query decomposition into self-contained lookups, merged retrieval | `retrieval/decompose.py` |

## Evaluation

On the 11 answerable golden questions (`lumen eval`):

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Toy lexical | 0.82 | 0.82 | 1.00 | 0.86 |
| Vector | 0.91 | 0.91 | 0.91 | 0.91 |
| BM25 | 0.73 | 0.82 | 0.91 | 0.80 |
| Hybrid (BM25 + vector, RRF) | 0.73 | 0.91 | 0.91 | 0.82 |
| **Hybrid + rerank** | **0.91** | **0.91** | **1.00** | **0.93** |

The corpus and golden set are small and synthetic, and these runs use the offline fallback embedder (spaCy word vectors) rather than a hosted model, so these numbers demonstrate the method rather than benchmark it. One question moves a score by about 9 points. The reranker's rules were also written after seeing the failures, so its gain is optimistic.

## Quickstart

```bash
docker compose up -d                       # Postgres 16 with pgvector
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[local,dev]"
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
cp .env.example .env                       # then export LUMEN_DSN (and OPENAI_API_KEY if you have one)

lumen sync                                 # index the sample corpus
lumen eval                                 # score every retriever
pytest -q                                  # 35 tests; database tests run in a throwaway schema
```

Runnable examples:

```bash
python examples/chunking.py                       # versions, dedup, table rows
python examples/semantic_search.py                # pgvector search with the version filter
python examples/evaluate_retrievers.py            # lexical vs vector vs hybrid vs rerank
python examples/access_control_and_freshness.py   # customer vs agent results; edit an article and re-sync
python examples/semantic_cache.py                 # near-repeat hits, safe misses, invalidation
python examples/query_decomposition.py            # multi-part question across three documents
```

With `OPENAI_API_KEY` set, the hosted embedding model (`text-embedding-3-small`) is used instead of the offline fallback. Switching models requires re-indexing, and `store.init_schema` refuses to mix vectors from different models.

## Project layout

```
src/lumen_rag/
  ingest/chunker.py        parsing, chunking, versions, audience labels
  embeddings.py            hosted API embedder + offline fallback
  store.py                 Postgres/pgvector schema, incremental sync, filtered search
  retrieval/lexical.py     keyword baseline
  retrieval/hybrid.py      BM25 + vector + Reciprocal Rank Fusion
  retrieval/rerank.py      reranking (cross-encoder + dependency-free fallback)
  retrieval/decompose.py   query decomposition for multi-part questions
  cache.py                 semantic answer cache
  evaluation.py            golden set, hit@k, MRR
  cli.py                   `lumen chunk | sync | eval`
data/corpus/               sample help center (public) and runbooks (internal)
data/golden.jsonl          evaluation questions
scripts/sync_job.py        scheduled sync entry point
examples/                  runnable examples
tests/                     unit, database and retrieval-quality tests
docs/design.md             design decisions and trade-offs
```

## Status and roadmap

- **Not yet exercised against live APIs:** `HostedEmbedder`, `CrossEncoderReranker` and `LLMDecomposer` are written to their documented APIs. The tests and the numbers above use the offline fallbacks.
- **Not yet implemented:** answer generation with citations, query rewriting with conversation memory, and the post-generation faithfulness check. The designs are in [docs/design.md](docs/design.md).
- **In-memory keyword index:** the BM25 leg is built from the corpus at startup, so it lags a sync until restart. Moving it to Postgres full-text search would fix that.
- **Coarse cache invalidation:** any content change clears the semantic cache. That is always correct, but invalidating only answers built from changed chunks would keep more hits.
