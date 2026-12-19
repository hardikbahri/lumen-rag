# Design decisions

How `lumen-rag` handles each hard part of support-doc retrieval: the failure mode it guards against, the decision, the reasoning and the trade-off.

## 1. Chunking a versioned, near-duplicate help center

**Challenge.** A help center has thousands of articles, many near-identical across product versions (3.1, 3.2). Plan limits live in tables, and runbooks contain shell commands. Users ask about a specific version or, more often, no version at all.

**Decisions**
- **Chunk by document structure.** Each section under a heading is a chunk. Only sections over 90 words are split, at paragraph boundaries. Code blocks are never split.
- **Keep the heading path in the chunk text** (`[API Rate Limits > Limits by plan]`) and as a field. A paragraph like "This clears after one second" means nothing without its heading.
- **Turn each table row into a self-contained sentence** that repeats the caption and column names (`Plan: Pro; Rate limit: 1,500 requests/min; Burst: 300`). A row split away from its header row can't be found by search.
- **Store identical text once.** The chunk id is a hash of document id plus text, and each chunk keeps the list of versions it appears in. Only text that differs between versions is stored twice.
- **Resolve "latest" at query time** from a `docs` table rather than a stored flag, so publishing a new version never rewrites old chunks.
- **Detect the version in the question with a regex first.** An LLM is a fallback for phrasings the regex can't catch.

**Trade-off.** One chunk may list several versions only if its text is identical in all of them. A page that mixes versions' values in one place, such as a changelog or comparison table, must be split per version, with the version written into the text.

## 2. Semantic search

**Challenge.** Customers describe symptoms ("keeps kicking him out"); the docs use product terms ("HTTP 429").

**Decisions**
- A hosted embedding API (`text-embedding-3-small`) rather than self-hosting at this scale.
- **pgvector in Postgres** rather than a dedicated vector database. A help center is small, and one system keeps filters, joins and transactions together.
- An HNSW index with cosine distance.
- An `embedding_model` column plus a guard that refuses to mix models, because vectors from different models aren't comparable.

**Known trap.** With pgvector before 0.8, a `WHERE` filter combined with an HNSW `ORDER BY ... LIMIT` filters *after* the approximate search, so a selective filter can return fewer than k rows. Fixes are iterative scans (pgvector 0.8+), partial indexes per filter value, or a higher `ef_search`.

## 3. Evaluation

**Challenge.** Knowing whether a change made retrieval better or worse.

**Decisions**
- **A golden set of questions in real user wording.** Questions generated from the chunks themselves make the system look better than it is.
- **Label the answer by a phrase the right chunk must contain**, not by chunk id. Ids change when text is edited; phrases survive.
- **Metrics:** hit@k (is the right chunk in the top k?) and MRR (how high did it rank?). Rank matters because the UI and the LLM only see the top few results.
- **Keep unanswerable questions in the set** to test abstention.

**Caution.** On a small set, one question moves a score by several points. Read the individual failures before acting on a small difference.

## 4. Hybrid search

**Challenge.** Many queries are exact error strings (`ERR_QUOTA_4021`), which embeddings blur. Others are vague descriptions, where keywords fail.

**Decision.** BM25 and vector search run side by side, each with the same version and audience filters. Their results are merged with Reciprocal Rank Fusion: score = Σ 1/(60 + rank). Ranks are comparable across the two legs; raw BM25 and cosine scores are not.

**Trade-off.** RRF counts both legs' votes equally, so a weak BM25 leg can outvote a correct vector result. On the sample set, hybrid raised hit@3 but lowered hit@1. Weighted fusion or a reranker addresses this.

## 5. Reranking

**Challenge.** The right chunk often ranks just outside the top 3 that the UI shows and the LLM reads.

**Decision.** Retrieve 10 candidates, rerank them with a cross-encoder that reads the question and each chunk together, and keep the top 3. Simply showing more results moves the problem elsewhere: more noise for the LLM, more tokens, and more for an agent to read.

**Latency.** A small cross-encoder over 10 short chunks on CPU typically adds tens of milliseconds. Set a latency budget, time each stage, confirm the quality gain on the golden set, and skip reranking when an exact identifier already matched at rank 1.

## 6. Messy queries (planned)

**Challenge.** Follow-ups ("what about on 3.1?"), vague symptoms and several questions in one message.

**Design.** Keep the last few turns per session. One small, fast LLM call returns JSON with three things: a standalone rewrite of the question, product-vocabulary search queries, and a clarifying question when something can't be resolved ("which account?"). A short product glossary in the prompt (error codes, plan names, section titles) lets rewrites map onto terms that exist in the docs. The original message is always searched too, so a bad rewrite can't replace a good result. The call is skipped when the question is already clean, or made only when first-pass retrieval confidence is low.

## 7. Wrong-version answers and hallucination (planned)

**Challenge.** Giving one version's figure for another, such as answering "1,500" when the user asked about 3.1, where the limit is 1,000.

**Design, in layers**
1. The version filter keeps other versions' chunks out entirely. The usual failure is that no version was detected, so the latest version was used.
2. Take the customer's version from their account record when it's known.
3. Label each chunk in the prompt with its version, and state the version in the answer.
4. **Verify after generation:** every number and claim must appear in a cited chunk whose version matches the question. Otherwise regenerate or abstain.

## 8. Access control and freshness

**Challenge.** Customers and support agents use the same copilot. Internal runbooks must never reach customers, and the docs change daily.

**Decisions**
- **Label every chunk at ingest** as `public` or `internal`, based on its source folder. Anything not explicitly public is internal (default deny), and the database column defaults to `internal`.
- **Take the role from the authenticated session, never from the question.** Filter in SQL, inside both retrieval legs and before ranking. Internal text is never sent to the LLM with an instruction not to reveal it, because a prompt can be talked out of that.
- Search functions default to the customer role, so forgetting the argument fails safe.
- **Incremental sync.** Compare the chunk ids produced by the current source with the ids in the database:
  - new ids are embedded and inserted,
  - shared ids only get their metadata refreshed,
  - ids that no longer exist are deleted. An edited paragraph produces a new id and its old id disappears from the source, so no edit tracking is needed.

  The sync runs in one transaction under an advisory lock. It can run on a schedule or be triggered by a CMS publish webhook.

**At larger scale,** first detect which documents changed (by file hash or `updated_at`), then run the same comparison within each changed document.

## 9. Cost and latency at high volume

**Challenge.** At tens of thousands of questions a day, LLM cost and response time dominate, and many questions are near-repeats ("what's the Pro rate limit" and "Pro plan limit?").

**First, measure.** Trace each stage's latency and token usage per request. A rough estimate already shows the split: query embeddings come to well under a million tokens a day at 50k questions, while generation is over a hundred million. Optimizing embeddings barely moves the bill.

**Decisions**
- **Semantic cache.** A hit needs question-embedding similarity above a threshold **and** an exact match on role, version, plan names and error codes. Similarity alone scored "Pro rate limit" against "Free rate limit" at 0.84, close to a true repeat's 0.90 with the local embedder. Each entry records the index revision it was built on, and any content-changing sync bumps the revision. Answers that depend on a specific customer's account are never cached.
- **Cost.** Route simple questions to a small model and escalate to a larger one on hard questions or failed checks, validated on the golden set. Use prompt caching (static instructions first, so the prefix is reused). Send 3 reranked chunks, not 10. Cap the output length.
- **Latency.** Stream the answer. Retrieval takes milliseconds; LLM calls take seconds. Use a faster model, fewer input and output tokens and parallel independent steps, and skip LLM calls that aren't needed.

## 10. Multi-part questions

**Challenge.** "We're on Pro and keep getting ERR_QUOTA_4022 in our nightly batch. Would Enterprise fix this, and what would it cost?" The answer spans three documents, and a single search returns only the strongest match.

**Decisions**
- **Decompose by facts to look up, not by sentences.** "Would upgrading fix this?" can't be searched directly. It's answered by reasoning over looked-up facts: what 4022 means, and each plan's burst limit.
- **Add a sub-question for conditions that could change the answer.** In the sample corpus, `/export` is limited to 10 requests/min on every plan, so if the batch job is exports, upgrading changes nothing.
- Retrieve per sub-question, merge the results and label which sub-question each chunk answers, so the generator can see what's missing.
- **Retrieval always returns something.** The sample corpus has no Enterprise pricing, so that sub-question returns rate-limit chunks. The generator must say "not in the docs, contact sales" rather than invent a price.
- Log unanswered sub-questions as documentation gaps. ERR_QUOTA_4022, for example, is explained only in an internal runbook.
- When one lookup depends on another's result, search iteratively (search, read, decide the next search, with a step limit).
