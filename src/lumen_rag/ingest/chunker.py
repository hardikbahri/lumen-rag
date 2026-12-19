"""Lumen Cloud ingestion: structure-aware chunking (option C), table rows as
sentences (option C), version-aware storage with chunk-level dedup."""
import hashlib, json, re, sys
from pathlib import Path
from bs4 import BeautifulSoup

MAX_WORDS = 90  # help-center sections are short; longer ones split at paragraph boundaries


def vkey(v):  # "3.10" must sort after "3.9"
    return tuple(int(x) for x in v.split("."))


# ---------- parsing: each parser returns (meta, blocks) ----------
# block = {"path": "Title > Section", "kind": "text"|"code"|"row", "text": str}

def parse_html(path):
    soup = BeautifulSoup(Path(path).read_text(), "html.parser")
    meta = {m["name"]: m["content"] for m in soup.find_all("meta") if m.get("name")}
    article = soup.find("article")  # nav and footer live outside it and are dropped
    title, section, blocks = "", "", []
    for el in article.find_all(["h1", "h2", "h3", "p", "ul", "pre", "table"], recursive=False):
        if el.name == "h1":
            title, section = el.get_text(strip=True), ""
        elif el.name in ("h2", "h3"):
            section = el.get_text(strip=True)
        else:
            p = " > ".join(x for x in (title, section) if x)
            if el.name == "table":
                blocks += table_rows(el, p)
            elif el.name == "pre":
                blocks.append({"path": p, "kind": "code", "text": el.get_text()})
            else:
                blocks.append({"path": p, "kind": "text", "text": el.get_text(" ", strip=True)})
    return meta, blocks


def table_rows(table, path):
    """Option C: each row becomes a self-contained sentence carrying caption, header names and values."""
    cap = table.find("caption").get_text(strip=True) if table.find("caption") else "Table"
    rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])] for tr in table.find_all("tr")]
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        facts = "; ".join(f"{h}: {v}" for h, v in zip(header, r))
        out.append({"path": path, "kind": "row", "text": f"{cap}. {facts}."})
    return out


def parse_md(path):
    raw = Path(path).read_text()
    m = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
    meta = dict(l.split(": ", 1) for l in m.group(1).splitlines())
    title, section, blocks = "", "", []
    for part in re.split(r"\n\s*\n(?=(?:[^`]|$))|(?<=```)\n", m.group(2)):  # paragraphs, fences stay whole
        part = part.strip()
        if not part:
            continue
        if part.startswith("# "):
            title, section = part[2:], ""
        elif part.startswith("## "):
            section = part[3:]
        else:
            p = " > ".join(x for x in (title, section) if x)
            kind = "code" if part.startswith("```") else "text"
            blocks.append({"path": p, "kind": kind, "text": part})
    return meta, blocks


# ---------- chunking (option C): by heading, split only oversized sections ----------

def chunk_blocks(blocks):
    chunks, cur, words, cur_path = [], [], 0, None

    def flush():
        nonlocal cur, words
        if cur:
            chunks.append({"path": cur_path, "kind": "text", "text": "\n".join(cur)})
        cur, words = [], 0

    for b in blocks:
        if b["kind"] == "row":                      # table rows are already complete chunks
            flush(); chunks.append(b); cur_path = None; continue
        n = len(b["text"].split())
        if b["path"] != cur_path:                   # new section -> new chunk
            flush(); cur_path = b["path"]
        if words + n > MAX_WORDS and cur:           # section too long -> split at a paragraph boundary
            flush()
        cur.append(b["text"]); words += n
    flush()
    for c in chunks:                                # the heading path travels with every chunk
        c["text"] = f"[{c['path']}]\n{c['text']}"
    return chunks


# ---------- audience: who may see a document. Default deny: only folders listed here are public ----------
PUBLIC_FOLDERS = {"help_center"}

def audience_of(path, corpus_dir):
    top = Path(path).relative_to(corpus_dir).parts[0]
    return "public" if top in PUBLIC_FOLDERS else "internal"


# ---------- storage: one copy of identical text, remembering which versions it applies to ----------

def ingest(corpus_dir):
    store = {}
    for f in sorted(Path(corpus_dir).rglob("*")):
        if f.suffix not in (".html", ".md"):
            continue
        meta, blocks = (parse_html if f.suffix == ".html" else parse_md)(f)
        for c in chunk_blocks(blocks):
            key = hashlib.sha1((meta["doc-id"] + c["text"]).encode()).hexdigest()[:10]
            rec = store.setdefault(key, {"id": key, "doc_id": meta["doc-id"], "path": c["path"],
                                         "kind": c["kind"], "text": c["text"], "versions": [],
                                         "source": f.name,
                                         "audience": audience_of(f, corpus_dir)})
            rec["versions"].append(meta["version"])
    latest = {}
    for r in store.values():
        v = max(r["versions"], key=vkey)
        latest[r["doc_id"]] = max(latest.get(r["doc_id"], v), v, key=vkey)
    for r in store.values():
        r["in_latest"] = latest[r["doc_id"]] in r["versions"]
    return store, latest


# ---------- query side: find a version in the question, otherwise use the latest ----------

VERSION_RE = re.compile(r"(?:\bv|\bversion\s+|\brelease\s+|\b)(\d+\.\d+(?:\.\d+)?)\b", re.I)

def detect_version(question):
    m = VERSION_RE.search(question)
    return m.group(1) if m else None
