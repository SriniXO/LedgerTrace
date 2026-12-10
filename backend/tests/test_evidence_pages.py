import pytest

from app.config import PAGES_DIR, QUESTIONS_FILE

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not QUESTIONS_FILE.exists() or not PAGES_DIR.exists(), reason="run download_data and parse_pdfs first"),
]


def test_evidence_pages_are_zero_based_and_match_parsed_pages():
    from scripts.check_evidence_pages import check_all

    results, problems = check_all()
    moved = {k: v for k, v in results.items() if k.startswith("on another page")}
    assert not moved, f"evidence found on a different page than stated: {moved}\n" + "\n".join(problems[:10])
    assert results["on stated page"] / sum(results.values()) > 0.9
