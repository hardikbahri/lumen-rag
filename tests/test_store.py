"""pgvector search, version filter, incremental sync, access control. Needs Postgres."""
from lumen_rag import config, evaluation, store


def test_sync_is_idempotent(conn, embedder):
    first = store.sync(conn, embedder, config.corpus_dir())
    second = store.sync(conn, embedder, config.corpus_dir())
    assert first["newly_embedded"] == 13
    assert second["newly_embedded"] == 0 and second["deleted_stale"] == 0


def test_version_filter_in_sql(conn, embedder):
    store.sync(conn, embedder, config.corpus_dir())
    ver, rows = store.search(conn, embedder, "what is the Pro plan rate limit on 3.1", k=5, role="agent")
    assert ver == "3.1"
    assert all("3.1" in r[2] for r in rows)


def test_edit_replaces_old_chunk(conn, embedder, corpus_copy):
    store.sync(conn, embedder, str(corpus_copy))
    art = corpus_copy / "help_center" / "rate-limits-v3.2.html"
    art.write_text(art.read_text(encoding="utf-8").replace("1,500", "1,800"), encoding="utf-8")
    stats = store.sync(conn, embedder, str(corpus_copy))
    assert stats["newly_embedded"] == 1 and stats["deleted_stale"] == 1
    assert conn.execute("SELECT count(*) FROM chunks WHERE text LIKE '%%1,500 requests/min%%'").fetchone()[0] == 0


def test_deleted_article_is_removed(conn, embedder, corpus_copy):
    store.sync(conn, embedder, str(corpus_copy))
    (corpus_copy / "help_center" / "billing-faq-v3.2.html").unlink()
    store.sync(conn, embedder, str(corpus_copy))
    assert conn.execute("SELECT count(*) FROM chunks WHERE doc_id='billing-faq'").fetchone()[0] == 0


def test_customers_never_get_internal_chunks(conn, embedder):
    store.sync(conn, embedder, config.corpus_dir())
    internal = {r[0] for r in conn.execute("SELECT id FROM chunks WHERE audience='internal'")}
    assert internal
    for g in evaluation.load_golden():
        _, rows = store.search(conn, embedder, g["q"], k=10, role="customer")
        assert not internal & {r[0] for r in rows}, g["q"]


def test_customer_is_the_default_role(conn, embedder):
    store.sync(conn, embedder, config.corpus_dir())
    _, rows = store.search(conn, embedder, "how do I reset a quota that hit its daily maximum", k=10)
    assert all("runbook" not in r[1].lower() for r in rows)


def test_agents_see_runbooks(conn, embedder):
    store.sync(conn, embedder, config.corpus_dir())
    _, rows = store.search(conn, embedder, "how do I reset a quota that hit its daily maximum", k=3, role="agent")
    assert any("ERR_QUOTA_4021" in r[1] for r in rows)
