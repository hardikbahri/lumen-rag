"""Settings, all overridable with environment variables (see .env.example)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def dsn():
    return os.environ.get("LUMEN_DSN", "dbname=lumen")


def corpus_dir():
    return os.environ.get("LUMEN_CORPUS", str(REPO_ROOT / "data" / "corpus"))


def golden_path():
    return os.environ.get("LUMEN_GOLDEN", str(REPO_ROOT / "data" / "golden.jsonl"))
