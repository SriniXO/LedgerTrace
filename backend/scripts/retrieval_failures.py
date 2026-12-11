"""Sort retrieval misses by type and save examples (A2.5 / A3.5).

Reads a results file from `python -m eval.run_eval ... --retrieval-only` and, for each question,
compares the top-k retrieved pages with the FinanceBench evidence pages:

  hit            every evidence page is in the top k
  partial        some, not all, evidence pages are in the top k
  wrong page     an evidence filing is retrieved, but not an evidence page
  wrong filing   the right company, but only other filings (e.g. another year or a 10-Q for a 10-K)
  wrong company  no retrieved chunk is from the evidence company

Writes eval/results/{results stem}_failures.md: counts, breakdown by question type, and examples.

Usage (from backend/):  python -m scripts.retrieval_failures [--results 01_dense_fixed_tune_retrieval] [--examples 5]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.config import PROCESSED_DIR
from app.dataset import load_questions, read_jsonl

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"
ORDER = ["hit", "partial", "wrong page", "wrong filing", "wrong company"]
FAILURES = ["wrong company", "wrong filing", "wrong page"]


def classify(retrieved: list[dict], evidence: list[dict], company: dict[str, str]) -> str:
    gold = {(e["doc_name"], int(e["evidence_page_num"])) for e in evidence}
    got = {(r["doc_name"], int(r["page"])) for r in retrieved}
    found = gold & got
    if found:
        return "hit" if found == gold else "partial"
    gold_docs = {d for d, _ in gold}
    if gold_docs & {d for d, _ in got}:
        return "wrong page"
    gold_cos = {company.get(d) for d in gold_docs}
    if gold_cos & {company.get(d) for d, _ in got}:
        return "wrong filing"
    return "wrong company"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="01_dense_fixed_tune_retrieval", help="results file stem in eval/results/")
    ap.add_argument("--examples", type=int, default=5, help="failure examples to save")
    args = ap.parse_args()

    path = RESULTS_DIR / f"{args.results}.json"
    if not path.exists():
        print(f"{path} missing; run `python -m eval.run_eval --config ... --split tune --retrieval-only`", file=sys.stderr)
        return 1
    res = json.loads(path.read_text(encoding="utf-8"))
    qs = {q["financebench_id"]: q for q in load_questions()}
    company = {d["doc_name"]: d["company"] for d in read_jsonl(PROCESSED_DIR / "documents.jsonl")}

    kinds, by_type = {}, defaultdict(Counter)
    for row in res["rows"]:
        q = qs[row["id"]]
        kinds[row["id"]] = classify(row["retrieved"], q["evidence"], company)
        by_type[q["question_type"]][kinds[row["id"]]] += 1
    counts = Counter(kinds.values())
    n = len(kinds)

    # examples: spread over failure kinds, in run order
    examples, per_kind = [], defaultdict(list)
    for row in res["rows"]:
        if kinds[row["id"]] in FAILURES:
            per_kind[kinds[row["id"]]].append(row)
    while len(examples) < args.examples and any(per_kind.values()):
        for k in FAILURES:
            if per_kind[k] and len(examples) < args.examples:
                examples.append(per_kind[k].pop(0))

    m = res["metrics"]
    lines = [
        f"# Retrieval failures: `{res['config']}` on `{res['split']}` ({n} questions)",
        "",
        f"Recall@5 **{m['recall_at_5']:.3f}**, MRR **{m['mrr']:.3f}**. "
        f"At least one evidence page in the top 5: **{counts['hit'] + counts['partial']}/{n}**.",
        "",
        "| Outcome | Questions | Meaning |",
        "|---|---|---|",
        f"| hit | {counts['hit']} | every evidence page in the top 5 |",
        f"| partial | {counts['partial']} | some evidence pages in the top 5 |",
        f"| wrong page | {counts['wrong page']} | right filing, wrong pages |",
        f"| wrong filing | {counts['wrong filing']} | right company, other filings only (e.g. wrong year / form) |",
        f"| wrong company | {counts['wrong company']} | no chunk from the right company |",
        "",
        "| Question type | " + " | ".join(ORDER) + " |",
        "|---|" + "---|" * len(ORDER),
        *[f"| {t} | " + " | ".join(str(c[k]) for k in ORDER) + " |" for t, c in sorted(by_type.items())],
        "",
        "## Examples",
    ]
    for row in examples:
        q = qs[row["id"]]
        ev = ", ".join(f"{e['doc_name']} p{e['evidence_page_num']}" for e in q["evidence"])
        got = ", ".join(f"{r['doc_name']} p{r['page']}" for r in row["retrieved"])
        lines += ["", f"### {row['id']}: {kinds[row['id']]}", f"- Question: {q['question']}",
                  f"- Evidence: {ev}", f"- Retrieved (top 5): {got}"]
    out = RESULTS_DIR / f"{args.results}_failures.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
