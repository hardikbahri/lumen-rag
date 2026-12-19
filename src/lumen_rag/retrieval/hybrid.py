"""Hybrid retrieval = BM25 keyword leg + vector leg, merged with Reciprocal Rank Fusion.
Both legs obey the same version filter. Each leg returns its top N candidates; RRF scores
each chunk by sum over legs of 1/(RRF_K + rank), so only ranks matter (scales differ between BM25 and cosine).
"""
import math, re
from ..ingest import chunker
from .. import store as vstore

RRF_K = 60      # standard constant; dampens the gap between rank 1 and rank 2
CANDIDATES = 20 # how deep each leg looks before fusing

def tokenize(s):
    s = s.lower()
    toks = re.findall(r"[a-z0-9]+", s)
    toks += re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)+", s)   # keep ERR_QUOTA_4021 whole as well as its parts
    return toks

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [self._count(tokenize(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = {}
        for t in self.tf:
            for w in t: df[w] = df.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}
    @staticmethod
    def _count(toks):
        d = {}
        for t in toks: d[t] = d.get(t, 0) + 1
        return d
    def score(self, q, i):
        s, tf = 0.0, self.tf[i]
        for w in set(tokenize(q)):
            if w in tf:
                f = tf[w]
                s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

class Hybrid:
    def __init__(self, conn, embedder, corpus_dir):
        self.conn, self.emb = conn, embedder
        self.store, self.latest = chunker.ingest(corpus_dir)
        self.ids = list(self.store)
        self.bm25 = BM25([self.store[i]["text"] for i in self.ids])

    def keyword_leg(self, q, ver, n, role="customer"):
        text_q = chunker.VERSION_RE.sub(" ", q)
        pool = [j for j, i in enumerate(self.ids)
                if (ver in self.store[i]["versions"] if ver else self.store[i]["in_latest"])
                and (role == "agent" or self.store[i]["audience"] == "public")]
        ranked = sorted(pool, key=lambda j: -self.bm25.score(text_q, j))
        return [self.ids[j] for j in ranked if self.bm25.score(text_q, j) > 0][:n]

    def vector_leg(self, q, n, role="customer"):
        _, rows = vstore.search(self.conn, self.emb, q, k=n, role=role)
        return [r[0] for r in rows]

    def search(self, q, k=3, mode="hybrid", role="customer"):
        ver = chunker.detect_version(q)
        kw = self.keyword_leg(q, ver, CANDIDATES, role) if mode != "vector" else []
        vec = self.vector_leg(q, CANDIDATES, role) if mode != "keyword" else []
        fused = {}
        for leg in (kw, vec):
            for rank, cid in enumerate(leg, 1):
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        top = sorted(fused, key=lambda c: -fused[c])[:k]
        return [(c, self.store[c]["text"], fused[c]) for c in top]
