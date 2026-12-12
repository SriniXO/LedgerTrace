"""Save retrieval failures per ablation row (A3.5): questions where no evidence page is in the top 5.

    python -m eval.failures --split tune            # every config with a results file
    python -m eval.failures --config 01_dense_fixed

Each miss is labelled by where the top hit landed: wrong company, right company but wrong filing
(another year/quarter), or right filing but wrong page. Writes eval/results/failures_{config}_{split}.md
with the count per label and 5 examples (labels mixed). Uses retrieval-only or full results.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import zip_longest

from eval.run_eval import RESULTS_DIR, load_split

N_EXAMPLES = 5


def company(doc_name: str) -> str:
    return doc_name.split("_")[0].upper()


def label(top: dict, evidence: list[dict]) -> str:
    gold_docs = {e["doc_name"] for e in evidence}
    if top["doc_name"] in gold_docs:
        return "right filing, wrong page"
    if company(top["doc_name"]) in {company(d) for d in gold_docs}:
        return "right company, wrong filing"
    return "wrong company"


def failures(result: dict, questions: dict[str, dict]) -> tuple[Counter, list[dict]]:
    misses = []
    for row in result["rows"]:
        if row["recall_at_k"] > 0 or not row["retrieved"]:
            continue
        q = questions[row["id"]]
        misses.append({"id": row["id"], "question": q["question"], "evidence": q["evidence"],
                       "retrieved": row["retrieved"], "label": label(row["retrieved"][0], q["evidence"])})
    counts = Counter(m["label"] for m in misses)
    groups = [[m for m in misses if m["label"] == lab] for lab, _ in counts.most_common()]
    mixed = [m for batch in zip_longest(*groups) for m in batch if m]  # one of each label in turn
    return counts, mixed[:N_EXAMPLES]


def to_markdown(name: str, split: str, n: int, counts: Counter, examples: list[dict]) -> str:
    lines = [f"# Retrieval failures: {name} ({split})", "",
             f"{sum(counts.values())} of {n} questions have no evidence page in the top 5.", ""]
    lines += [f"- {lab}: {c}" for lab, c in counts.most_common()] + [""]
    for i, m in enumerate(examples, 1):
        gold = ", ".join(sorted({f"{e['doc_name']} p{e['evidence_page_num']}" for e in m["evidence"]}))
        got = ", ".join(f"{r['doc_name']} p{r['page']}" for r in m["retrieved"][:3])
        question = " ".join(m["question"].split())
        lines += [f"## {i}. {m['label']} ({m['id']})", "",
                  f"- Question: {question[:300]}{'...' if len(question) > 300 else ''}",
                  f"- Evidence: {gold}", f"- Top 3 retrieved: {got}", ""]
    return "\n".join(lines)


def result_files(split: str, config: str | None) -> dict[str, dict]:
    """One result per config; a full run wins over a retrieval-only run; partial (--limit) runs skipped."""
    out: dict[str, dict] = {}
    for path in sorted(RESULTS_DIR.glob(f"*_{split}*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("split") != split or r.get("limit") or r["settings"].get("retriever") == "gold":
            continue
        if config and r["config"] != config:
            continue
        if r["config"] not in out or not r["retrieval_only"]:
            out[r["config"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune", choices=["tune", "test"])
    ap.add_argument("--config")
    args = ap.parse_args()
    questions = {q["financebench_id"]: q for q in load_split(args.split)}
    found = result_files(args.split, args.config)
    if not found:
        raise SystemExit("no results found: run eval.run_eval first")
    for name, result in found.items():
        counts, examples = failures(result, questions)
        path = RESULTS_DIR / f"failures_{name}_{args.split}.md"
        path.write_text(to_markdown(name, args.split, len(result["rows"]), counts, examples), encoding="utf-8")
        print(f"{name}: {sum(counts.values())} misses {dict(counts)} -> {path.name}")


if __name__ == "__main__":
    main()
