"""Score lexical, vector, BM25, hybrid and hybrid+rerank on the golden set."""
from lumen_rag import evaluation

evaluation.run_all()
