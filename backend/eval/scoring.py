"""Scoring (B2.5): numeric match within 1% for number answers, LLM judge for text answers.
Also page-level retrieval metrics (Recall@k, reciprocal rank), which need no LLM calls.
"""

from __future__ import annotations

import re

from app.llm.answer import CITATION
from app.llm.client import complete

TOLERANCE = 0.01  # 1% relative

# A gold answer is "numeric" when it is just a number: $1577.00, 24.26, 1.9%, -0.02
_NUMERIC_GOLD = re.compile(r"^\s*-?\$?\s*-?[\d,]*\.?\d+\s*%?\s*$")
# Numbers inside a free-text answer, with an optional % or scale word after them
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
_SCALE = re.compile(r"\s*(%|billion|million|thousand|bn|mn|[bmk]\b)", re.IGNORECASE)

JUDGE_PROMPT = """You are grading an answer to a question about a company's SEC filing.

Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

The candidate is CORRECT if it states the same key facts and figures as the reference (small rounding
differences are fine) and does not contradict it. Extra correct detail is fine. A refusal is INCORRECT.
Reply with exactly one word: CORRECT or INCORRECT."""


def is_numeric_answer(gold: str) -> bool:
    return bool(_NUMERIC_GOLD.match(gold))


def _numbers(text: str) -> list[tuple[float, str]]:
    """(value, unit) for every number in ``text``; unit is '%', a scale word, or ''."""
    out = []
    for m in _NUMBER.finditer(text):
        unit = _SCALE.match(text, m.end())
        out.append((float(m.group().replace(",", "")), unit.group(1).lower() if unit else ""))
    return out


def numeric_match(gold: str, prediction: str) -> bool:
    """True if any number in ``prediction`` is within 1% of the gold number.

    Signs are ignored ("decreased by 1.7%" matches -1.7%). A number with a scale word may be off by
    x1000 ("$1.577 billion" matches $1577 million); a percent may be a ratio ("66%" matches 0.66).
    """
    g = abs(_numbers(gold)[0][0])
    gold_pct = gold.strip().endswith("%")
    tol = max(TOLERANCE * g, 1e-9)
    prediction = CITATION.sub(" ", prediction)  # citation markers are not numbers
    for v, unit in _numbers(prediction):
        candidates = [v]
        if unit == "%" and not gold_pct:
            candidates.append(v / 100)
        elif gold_pct and unit != "%":
            candidates.append(v * 100)
        if unit and unit != "%":
            candidates += [v * 1000, v / 1000]
        if any(abs(c - g) <= tol for c in candidates):
            return True
    return False


def judge(question: str, reference: str, candidate: str, *, model: str | None = None) -> tuple[bool, dict]:
    """LLM judge for text answers. Returns (correct, llm usage)."""
    r = complete(
        JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate),
        model=model,
        max_tokens=1024,
    )
    verdict = re.search(r"\b(INCORRECT|CORRECT)\b", r.text.upper())  # tolerates "**CORRECT**", "Correct."
    usage = {"input_tokens": r.input_tokens or 0, "output_tokens": r.output_tokens or 0, "cached": r.cached}
    return bool(verdict) and verdict.group(1) == "CORRECT", usage


def score_answer(question: str, gold: str, prediction: str, abstained: bool, *, judge_model: str | None = None) -> dict:
    """{"correct": bool, "method": "abstained"|"numeric"|"judge", plus judge token usage}."""
    if abstained:
        return {"correct": False, "method": "abstained"}
    if is_numeric_answer(gold):
        return {"correct": numeric_match(gold, prediction), "method": "numeric"}
    correct, usage = judge(question, gold, prediction, model=judge_model)
    return {"correct": correct, "method": "judge", "judge_usage": usage}


def retrieval_metrics(chunks: list[dict], evidence: list[dict], k: int = 5) -> dict:
    """Page-level Recall@k (share of evidence pages in the top k) and reciprocal rank of the first hit."""
    gold = {(e["doc_name"], int(e["evidence_page_num"])) for e in evidence}
    ranked = [(c["doc_name"], int(c["page"])) for c in chunks[:k]]
    recall = len(gold & set(ranked)) / len(gold) if gold else 0.0
    rr = next((1 / i for i, p in enumerate(ranked, 1) if p in gold), 0.0)
    return {"recall_at_k": recall, "reciprocal_rank": rr}
