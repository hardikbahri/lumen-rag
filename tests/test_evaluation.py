"""Metric arithmetic. No database needed."""
from lumen_rag import evaluation


def test_first_hit_rank():
    assert evaluation.first_hit_rank(["a", "b PHRASE", "c"], "phrase") == 2
    assert evaluation.first_hit_rank(["a"], "phrase") is None


def test_metrics():
    golden = [{"q": "q1", "must_contain": "x"}, {"q": "q2", "must_contain": "y"},
              {"q": "q3", "must_contain": "z"}, {"q": "q4", "must_contain": None}]
    results = {"q1": ["x"], "q2": ["-", "y"], "q3": ["-", "-"]}
    rep = evaluation.evaluate(lambda q: results[q], golden, k=5)
    assert rep["n"] == 3                         # the unanswerable question is excluded
    assert rep["hit@1"] == 1 / 3
    assert rep["hit@5"] == 2 / 3
    assert abs(rep["MRR"] - (1 + 0.5 + 0) / 3) < 1e-9


def test_golden_set_loads():
    golden = evaluation.load_golden()
    assert len(golden) >= 10 and all("q" in g for g in golden)
