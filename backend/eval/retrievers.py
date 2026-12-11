"""Retrievers for the eval, picked by the config's ``retriever`` key. All follow the agreed interface:

    retrieve(question: str, cfg: dict) -> list[chunk]   # best first; chunk has doc_name, page, text, score, ...

- ``gold``: stand-in that returns the question's FinanceBench evidence pages (perfect retrieval).
  Lets the answer prompt and scoring be built and tested before real retrieval exists.
- ``real``: A's ``app.retrieval.retrieve`` (A2.4 onwards).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache

from app.config import PAGES_DIR, PROCESSED_DIR
from app.dataset import load_questions, read_jsonl

Retriever = Callable[[str, dict], list[dict]]


@lru_cache(maxsize=1)
def _evidence_by_question() -> dict[str, list[dict]]:
    return {q["question"]: q["evidence"] for q in load_questions()}


@lru_cache(maxsize=1)
def _doc_meta() -> dict[str, dict]:
    return {d["doc_name"]: d for d in read_jsonl(PROCESSED_DIR / "documents.jsonl")}


@lru_cache(maxsize=128)
def _page_texts(doc_name: str) -> list[str]:
    with open(PAGES_DIR / f"{doc_name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def gold_retrieve(question: str, cfg: dict) -> list[dict]:
    """The evidence pages of ``question``, one chunk per page (duplicates removed)."""
    chunks, seen = [], set()
    for e in _evidence_by_question()[question]:
        key = (e["doc_name"], int(e["evidence_page_num"]))
        if key in seen:
            continue
        seen.add(key)
        meta = _doc_meta().get(key[0], {})
        chunks.append({
            "chunk_id": f"{key[0]}::gold::{key[1]}",
            "doc_name": key[0],
            "company": meta.get("company"),
            "period": meta.get("period"),
            "filing_type": meta.get("filing_type"),
            "section": None,
            "page": key[1],
            "chunk_type": "page",
            "text": _page_texts(key[0])[key[1]],
            "score": 1.0,
        })
    return chunks[: cfg.get("top_k", 5)]


def get_retriever(name: str) -> Retriever:
    if name == "gold":
        return gold_retrieve
    if name == "real":
        try:
            from app.retrieval import retrieve
        except ImportError as exc:
            raise SystemExit("retriever 'real' needs app.retrieval.retrieve (A2.4), which does not exist yet") from exc
        return retrieve
    raise SystemExit(f"unknown retriever {name!r}: use 'gold' or 'real'")
