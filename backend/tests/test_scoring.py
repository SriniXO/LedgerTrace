"""Scoring tests. No real LLM calls."""

import pytest

from eval import scoring


@pytest.mark.parametrize("gold", ["$1577.00", "24.26", "1.9%", "-0.02", "0"])
def test_numeric_gold_detected(gold):
    assert scoring.is_numeric_answer(gold)


@pytest.mark.parametrize("gold", ["The consumer segment shrunk by 0.9% organically.", "Yes", "$1577 million"])
def test_text_gold_not_numeric(gold):
    assert not scoring.is_numeric_answer(gold)


@pytest.mark.parametrize("gold, prediction, expected", [
    ("$1577.00", "Capital expenditure was $1,577 million [1].", True),
    ("$1577.00", "About $1,590 million.", True),            # within 1%
    ("$1577.00", "About $1,600 million.", False),           # 1.5% off
    ("$1577.00", "Capex was $1.577 billion.", True),        # scale word
    ("0.66", "The quick ratio is 66% [2].", True),          # percent vs ratio
    ("65.4%", "Gross margin was 65.4% [1].", True),
    ("-0.02", "It fell by 0.02 [1].", True),                # sign ignored
    ("0", "The change was 0 [1].", True),
    ("24.26", "Nothing relevant here.", False),
    ("1.33", "See [1] and [2].", False),                    # citation markers ignored
])
def test_numeric_match(gold, prediction, expected):
    assert scoring.numeric_match(gold, prediction) is expected


def test_score_answer_routes(monkeypatch):
    assert scoring.score_answer("q", "$1577.00", "Cannot answer.", True) == {"correct": False, "method": "abstained"}
    assert scoring.score_answer("q", "$1577.00", "$1,577 million", False) == {"correct": True, "method": "numeric"}

    monkeypatch.setattr(scoring, "judge", lambda *a, **k: (True, {"input_tokens": 5, "output_tokens": 1}))
    s = scoring.score_answer("q", "The segment shrank by 0.9%.", "It shrank 0.9% [1].", False)
    assert s["correct"] and s["method"] == "judge"


def test_retrieval_metrics():
    evidence = [{"doc_name": "A", "evidence_page_num": "3"}, {"doc_name": "A", "evidence_page_num": "7"}]
    chunks = [{"doc_name": "A", "page": 1}, {"doc_name": "A", "page": 3}, {"doc_name": "B", "page": 7}]
    assert scoring.retrieval_metrics(chunks, evidence) == {"recall_at_k": 0.5, "reciprocal_rank": 0.5}
    assert scoring.retrieval_metrics([], evidence) == {"recall_at_k": 0.0, "reciprocal_rank": 0.0}
