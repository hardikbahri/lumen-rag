"""Rerank the hybrid top-N down to the few chunks the UI shows.
Pipeline: hybrid retrieves CANDIDATES (10) -> reranker re-scores (question, chunk) pairs -> keep top K.

Two rerankers behind one interface `rerank(question, [(id, text, prior)]) -> same tuples, best first`:
  CrossEncoderReranker : the real thing (small MS MARCO cross-encoder, ~22M params, CPU-friendly).
                         Written to the sentence-transformers API, NEVER RUN here (model download is blocked).
  LightReranker        : dependency-free fallback. Stemmed, IDF-weighted query coverage + exact-identifier bonus
                         + a small prior from the hybrid score. No ML model. Rules are generic, not tuned per question.
"""
import math, re, time
from ..ingest import chunker

CANDIDATES = 10
STOP = {"what","is","the","on","a","an","of","for","in","how","do","does","i","to","and","it","my","me",
        "can","get","we","our","are","be","when","they","that","this","with","at","by","or","if","do","did","says","say"}
IDENT = re.compile(r"[A-Za-z]+(?:_[A-Za-z0-9]+)+")

def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w

def stems(s):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

class LightReranker:
    name = "light"
    def __init__(self, corpus_texts):
        n = len(corpus_texts)
        df = {}
        for t in corpus_texts:
            for w in set(stems(t)): df[w] = df.get(w, 0) + 1
        self.idf = lambda w: math.log(1 + (n - df.get(w, 0) + .5) / (df.get(w, 0) + .5))
    def rerank(self, q, cands):
        q = chunker.VERSION_RE.sub(" ", q)
        qs = set(stems(q)); total = sum(self.idf(w) for w in qs) or 1
        idents = {m.lower() for m in IDENT.findall(q)}
        out = []
        for cid, text, prior in cands:
            ts = set(stems(text))
            cover = sum(self.idf(w) for w in qs & ts) / total          # share of the question's weight found in the chunk
            ident = 1.0 if any(i in text.lower() for i in idents) else 0.0
            out.append((cid, text, cover + ident + 5 * prior))
        return sorted(out, key=lambda c: -c[2])

class CrossEncoderReranker:
    name = "cross-encoder"
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(model)
    def rerank(self, q, cands):
        scores = self.m.predict([(q, t) for _, t, _ in cands])
        return sorted(((c, t, float(s)) for (c, t, _), s in zip(cands, scores)), key=lambda x: -x[2])

class Pipeline:
    def __init__(self, hybrid_search, reranker):
        self.h, self.r = hybrid_search, reranker
        self.last_ms = {}
    def search(self, q, k=3, role="customer"):
        t0 = time.perf_counter()
        cands = self.h.search(q, k=CANDIDATES, mode="hybrid", role=role)
        t1 = time.perf_counter()
        out = self.r.rerank(q, cands)[:k]
        self.last_ms = {"retrieve": (t1 - t0) * 1000, "rerank": (time.perf_counter() - t1) * 1000}
        return out
