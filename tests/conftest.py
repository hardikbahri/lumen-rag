import os, shutil
import pytest

from lumen_rag import config


@pytest.fixture
def corpus_copy(tmp_path):
    """A writable copy of the sample corpus, so tests can edit articles."""
    dst = tmp_path / "corpus"
    shutil.copytree(config.corpus_dir(), dst)
    return dst


@pytest.fixture(scope="session")
def embedder():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_md"):
        pytest.skip("spaCy model en_core_web_md not installed")
    from lumen_rag.embeddings import LocalEmbedder
    return LocalEmbedder()


@pytest.fixture
def conn(embedder):
    """Postgres connection inside a throwaway schema, so tests never touch real tables."""
    from lumen_rag import store
    try:
        c = store.connect(os.environ.get("LUMEN_TEST_DSN") or config.dsn())
    except Exception as e:
        pytest.skip(f"Postgres with pgvector not reachable: {e}")
    c.execute("DROP SCHEMA IF EXISTS lumen_test CASCADE")
    c.execute("CREATE SCHEMA lumen_test")
    c.execute("SET search_path TO lumen_test, public")
    store.init_schema(c, embedder)
    yield c
    c.execute("DROP SCHEMA IF EXISTS lumen_test CASCADE")
    c.close()
