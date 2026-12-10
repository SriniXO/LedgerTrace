"""Check that FinanceBench evidence_page_num lines up with our parsed (zero-based) pages.

For each evidence item, find the page whose text best contains the evidence snippet and compare it
with the stated page. Retrieval metrics (page Recall@5, MRR) are only valid if these line up.

Usage (from backend/):  python -m scripts.check_evidence_pages
"""

import re
import sys
from collections import Counter

from app.config import PAGES_DIR
from app.dataset import load_questions
from app.ingest.parse_pdf import read_pages

FOUND_THRESHOLD = 0.6  # share of the snippet's word 4-grams that must appear on a page


def ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def coverage(snippet: set, page_text: str) -> float:
    return len(snippet & ngrams(page_text)) / len(snippet) if snippet else 0.0


def check_all() -> tuple[Counter, list[str]]:
    results: Counter = Counter()
    problems: list[str] = []
    page_cache: dict[str, list[str]] = {}

    for q in load_questions():
        for ev in q["evidence"]:
            name, stated = ev["doc_name"], ev["evidence_page_num"]
            if name not in page_cache:
                page_cache[name] = [p["text"] for p in read_pages(PAGES_DIR / f"{name}.jsonl")]
            pages = page_cache[name]
            snippet = ngrams(ev["evidence_text"])
            if len(snippet) < 3:
                results["snippet too short to check"] += 1
                continue

            stated_cov = coverage(snippet, pages[stated]) if stated < len(pages) else 0.0
            if stated_cov >= FOUND_THRESHOLD:
                results["on stated page"] += 1
                continue

            best_page, best_cov = max(enumerate(coverage(snippet, t) for t in pages), key=lambda x: x[1])
            if best_cov < FOUND_THRESHOLD:
                results["not found in extracted text"] += 1
                problems.append(f"{q['financebench_id']} {name} p{stated}: best {best_cov:.2f} on p{best_page}")
            else:
                results[f"on another page (offset {best_page - stated:+d})"] += 1
                problems.append(f"{q['financebench_id']} {name}: stated p{stated}, found p{best_page}")
    return results, problems


def main() -> int:
    results, problems = check_all()
    total = sum(results.values())
    for label, n in results.most_common():
        print(f"{n:4d} / {total}  {label}")
    if problems:
        print("\nexamples:")
        for line in problems[:15]:
            print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
