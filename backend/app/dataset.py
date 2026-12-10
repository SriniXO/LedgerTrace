"""Load FinanceBench questions and document metadata."""

import json
from pathlib import Path

from app.config import DOCUMENTS_FILE, QUESTIONS_FILE


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return read_jsonl(path)


def load_documents(path: Path = DOCUMENTS_FILE) -> dict[str, dict]:
    """Return document metadata keyed by doc_name."""
    return {row["doc_name"]: row for row in read_jsonl(path)}


def required_doc_names(questions: list[dict]) -> set[str]:
    """Every filing referenced by a question or its evidence."""
    names = {q["doc_name"] for q in questions}
    names |= {e["doc_name"] for q in questions for e in q["evidence"]}
    return names
