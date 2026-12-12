from eval.failures import failures, label, to_markdown

EVIDENCE = [{"doc_name": "3M_2018_10K", "evidence_page_num": 59}]


def test_label():
    assert label({"doc_name": "3M_2018_10K", "page": 3}, EVIDENCE) == "right filing, wrong page"
    assert label({"doc_name": "3M_2022_10K", "page": 59}, EVIDENCE) == "right company, wrong filing"
    assert label({"doc_name": "AMD_2022_10K", "page": 59}, EVIDENCE) == "wrong company"


def test_failures_keeps_only_misses_and_mixes_labels():
    def row(i, doc, recall):
        return {"id": f"q{i}", "recall_at_k": recall, "retrieved": [{"doc_name": doc, "page": 1}]}

    rows = [row(0, "3M_2018_10K", 1.0)] + [row(i, "AMD_2022_10K", 0.0) for i in range(1, 7)] + [row(7, "3M_2022_10K", 0.0)]
    questions = {f"q{i}": {"question": f"question {i}", "evidence": EVIDENCE} for i in range(8)}
    counts, examples = failures({"rows": rows}, questions)
    assert counts == {"wrong company": 6, "right company, wrong filing": 1}
    assert len(examples) == 5 and {e["label"] for e in examples} == set(counts)
    md = to_markdown("x", "tune", 8, counts, examples)
    assert "7 of 8 questions" in md and "3M_2018_10K p59" in md
