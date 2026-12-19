"""Query decomposition for multi-part questions.
One search with the whole message finds only the part with the strongest match (the error code).
Instead, an LLM splits the message by INFORMATION NEEDS (facts to look up), not by sentences,
carrying context into each sub-question so it stands alone. Each sub-question goes through the normal
hybrid + rerank pipeline; results are merged and labelled with the sub-question they answer, so the
generator can see which parts are covered and which are not (and must say "not in our docs" for those).

LLMDecomposer is written to the OpenAI chat-completions API shape and was NEVER RUN (no network here).
FixedDecomposer returns a hand-written decomposition for tests and offline runs.
"""
import json, os

PROMPT = """You split a customer support message into the separate facts that must be looked up in the
product documentation to answer it fully.
Rules:
- One sub-question per fact to look up, not per sentence. "Would upgrading fix this?" is not a lookup;
  turn it into the facts that decide it (e.g. the limit on each plan).
- Each sub-question must stand alone: carry over plan names, error codes, versions from the message.
- Add a sub-question for any condition that could change the answer (e.g. endpoint-specific limits).
- At most 4 sub-questions. If the message cannot be understood, set needs_clarification.
Return JSON: {"sub_questions": ["..."], "needs_clarification": null}"""

class LLMDecomposer:
    def __init__(self, model="gpt-4o-mini", base=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")):
        self.model, self.base, self.key = model, base, os.environ.get("OPENAI_API_KEY")
    def decompose(self, message, history=()):
        import urllib.request
        msgs = [{"role": "system", "content": PROMPT}, *history, {"role": "user", "content": message}]
        body = json.dumps({"model": self.model, "messages": msgs, "temperature": 0,
                           "response_format": {"type": "json_object"}}).encode()
        req = urllib.request.Request(f"{self.base}/chat/completions", body,
                                     {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        try:
            out = json.loads(json.load(urllib.request.urlopen(req, timeout=10))["choices"][0]["message"]["content"])
            subs = [s for s in out.get("sub_questions", []) if isinstance(s, str) and s.strip()][:4]
            return subs or [message], out.get("needs_clarification")
        except Exception:
            return [message], None          # any failure: fall back to the original message

class FixedDecomposer:
    def __init__(self, subs): self.subs = subs
    def decompose(self, message, history=()): return self.subs, None

def retrieve_multi(pipeline, message, subs, role, per_q=2):
    """Search the original message plus every sub-question; keep the top per_q for each.
    Sequential here; in production run them in parallel with a connection pool."""
    merged = {}
    for q in [message, *subs]:
        for cid, text, score in pipeline.search(q, k=per_q, role=role):
            merged.setdefault(cid, {"text": text, "for": []})["for"].append(q)
    return merged
