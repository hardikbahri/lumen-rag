"""Embedders. The real target is the hosted API (decision A). The local one exists only
so the plumbing can be tested where the hosted API cannot be reached."""
import json, os, time, urllib.request
import numpy as np


class HostedEmbedder:
    """Calls an OpenAI-compatible /v1/embeddings endpoint. Needs OPENAI_API_KEY.
    NOTE: written to the documented API shape but not run in the build environment (no network)."""
    def __init__(self, model="text-embedding-3-small", dim=1536, base="https://api.openai.com/v1", batch=96):
        self.model, self.dim, self.base, self.batch = model, dim, base, batch
        self.name = f"hosted:{model}"

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch):
            body = json.dumps({"model": self.model, "input": texts[i:i + self.batch]}).encode()
            req = urllib.request.Request(f"{self.base}/embeddings", body, {
                "Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
            for attempt in range(4):                       # retry with backoff on rate limits / blips
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        data = json.load(r)["data"]
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
            out += [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
        return out


class LocalEmbedder:
    """Offline fallback: averaged GloVe-style word vectors from spaCy. Much weaker than a real sentence
    embedding model, so scores from it say little about real search quality."""
    dim = 300
    name = "local:spacy-en_core_web_md"

    def __init__(self):
        import spacy
        self.nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"])

    def embed(self, texts):
        out = []
        for t in texts:
            vs = [w.vector for w in self.nlp(t) if w.has_vector and not w.is_stop and w.is_alpha] or [np.ones(self.dim)]
            v = np.mean(vs, axis=0)
            out.append((v / np.linalg.norm(v)).tolist())
        return out


def get_embedder():
    """Hosted model when OPENAI_API_KEY is set, otherwise the local fallback."""
    return HostedEmbedder() if os.environ.get("OPENAI_API_KEY") else LocalEmbedder()
