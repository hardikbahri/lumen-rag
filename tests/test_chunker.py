"""Parsing, chunking, version-aware dedup, audience labels. No database needed."""
import pytest

from lumen_rag import config
from lumen_rag.ingest import chunker
from lumen_rag.retrieval import lexical


@pytest.fixture(scope="module")
def ingested():
    return chunker.ingest(config.corpus_dir())


def test_identical_text_is_stored_once_with_all_versions(ingested):
    chunks, _ = ingested
    assert len(chunks) == 13
    shared = [c for c in chunks.values() if c["versions"] == ["3.1", "3.2"]]
    assert shared, "unchanged sections of the rate-limit article should be shared by 3.1 and 3.2"


def test_latest_version_per_document(ingested):
    _, latest = ingested
    assert latest["rate-limits"] == "3.2"


def test_table_rows_become_self_contained_sentences(ingested):
    chunks, _ = ingested
    texts = [c["text"] for c in chunks.values()]
    assert any("Plan: Pro; Rate limit: 1,500 requests/min" in t for t in texts)
    assert any("Plan: Pro; Rate limit: 1,000 requests/min" in t for t in texts)


def test_heading_path_travels_with_the_chunk(ingested):
    chunks, _ = ingested
    assert all(c["text"].startswith("[") for c in chunks.values())


def test_code_block_is_not_split(ingested):
    chunks, _ = ingested
    code = [c["text"] for c in chunks.values() if "```bash" in c["text"]]
    assert len(code) == 1 and code[0].count("```") == 2


def test_audience_default_deny(ingested):
    chunks, _ = ingested
    for c in chunks.values():
        expected = "public" if c["source"] in {"rate-limits-v3.1.html", "rate-limits-v3.2.html",
                                               "billing-faq-v3.2.html"} else "internal"
        assert c["audience"] == expected, c["source"]


@pytest.mark.parametrize("q,ver", [("Pro limit on 3.1", "3.1"), ("in version 3.2", "3.2"),
                                    ("v3.10 limits", "3.10"), ("what is the Pro limit", None)])
def test_detect_version(q, ver):
    assert chunker.detect_version(q) == ver


def test_vkey_sorts_numerically():
    assert chunker.vkey("3.10") > chunker.vkey("3.9")


@pytest.mark.parametrize("q,expected", [
    ("What is the Pro plan rate limit on 3.2?", "1,500 requests/min"),
    ("What is the Pro plan rate limit on 3.1?", "1,000 requests/min"),
    ("What is the Pro plan rate limit?", "1,500 requests/min"),
    ("ERR_QUOTA_4021 how to fix", "ERR_QUOTA_4021"),
    ("Free plan rate limit on 3.1", "100 requests/min"),
])
def test_version_filter_picks_the_right_row(ingested, q, expected):
    chunks, latest = ingested
    _, hits = lexical.search(chunks, latest, q, k=1)
    assert expected in hits[0]["text"]


def test_unknown_version_returns_nothing(ingested):
    chunks, latest = ingested
    _, hits = lexical.search(chunks, latest, "Pro plan rate limit on 3.0", k=1)
    assert hits == []
