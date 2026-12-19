"""Simple IDF-weighted keyword search with the version filter. Used as a baseline in the evaluation; BM25 in hybrid.py is the production keyword leg."""
import math, re
from ..ingest.chunker import VERSION_RE, detect_version


def search(store, latest, question, k=3):
    """Keyword baseline with the version filter applied before scoring."""
    ver = detect_version(question)
    pool = [r for r in store.values() if (ver in r["versions"] if ver else r["in_latest"])]
    text_q = VERSION_RE.sub(" ", question)           # the version was used as a filter, not as a search word
    filler = {"what", "is", "the", "on", "a", "of", "for", "in", "how", "do", "does", "i", "to", "and", "it", "my", "me"}
    toks = lambda s: set(re.findall(r"[a-z0-9_]+", s.lower()))
    q = toks(text_q) - filler
    df = {t: sum(t in toks(r["text"]) for r in store.values()) for t in q}
    idf = {t: math.log((len(store) + 1) / (1 + df[t])) + 1 for t in q}   # rare words count more
    scored = sorted(pool, key=lambda r: -sum(idf[t] for t in q & toks(r["text"])))
    return ver, scored[:k]
