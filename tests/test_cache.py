"""Semantic cache hits near-repeats, never confuses plan/version/role, invalidates on edits."""
import pytest

from lumen_rag import cache, store


@pytest.fixture
def cached(conn, embedder, corpus_copy):
    cache.init(conn, embedder)
    store.sync(conn, embedder, str(corpus_copy))
    calls = []

    def generate(q, role):
        calls.append(q)
        _, rows = store.search(conn, embedder, q, k=1, role=role)
        return rows[0][1], [rows[0][0]]

    ask = lambda q, role="customer": cache.answer(conn, embedder, q, role, generate)
    return ask, calls, corpus_copy


def test_near_repeat_hits(cached):
    ask, calls, _ = cached
    ask("what's the Pro rate limit")
    _, m = ask("Pro plan limit?")
    assert m["hit"] and len(calls) == 1


@pytest.mark.parametrize("q,role", [("what's the Free rate limit", "customer"),
                                    ("what's the Pro rate limit on 3.1", "customer"),
                                    ("what's the Pro rate limit", "agent")])
def test_different_plan_version_or_role_misses(cached, q, role):
    ask, calls, _ = cached
    ask("what's the Pro rate limit")
    _, m = ask(q, role)
    assert not m["hit"]


def test_content_change_invalidates(cached, conn, embedder):
    ask, calls, corpus = cached
    ask("what's the Pro rate limit")
    art = corpus / "help_center" / "rate-limits-v3.2.html"
    art.write_text(art.read_text(encoding="utf-8").replace("1,500", "1,800"), encoding="utf-8")
    store.sync(conn, embedder, str(corpus))
    text, m = ask("Pro plan limit?")
    assert not m["hit"] and "1,800" in text
