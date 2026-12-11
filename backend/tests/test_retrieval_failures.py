import pytest

from scripts.retrieval_failures import classify

COMPANY = {"A_2022_10K": "A", "A_2021_10K": "A", "B_2022_10K": "B"}
EV = [{"doc_name": "A_2022_10K", "evidence_page_num": 5}, {"doc_name": "A_2022_10K", "evidence_page_num": 6}]


def got(*pairs):
    return [{"doc_name": d, "page": p} for d, p in pairs]


@pytest.mark.parametrize("retrieved, kind", [
    (got(("A_2022_10K", 5), ("A_2022_10K", 6)), "hit"),
    (got(("B_2022_10K", 1), ("A_2022_10K", 6)), "partial"),
    (got(("A_2022_10K", 9), ("B_2022_10K", 5)), "wrong page"),
    (got(("A_2021_10K", 5), ("B_2022_10K", 5)), "wrong filing"),
    (got(("B_2022_10K", 5)), "wrong company"),
])
def test_classify(retrieved, kind):
    assert classify(retrieved, EV, COMPANY) == kind
