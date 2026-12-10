"""Extract text from a filing PDF, one record per page.

Page numbers are zero-based, matching both PyMuPDF and FinanceBench's ``evidence_page_num``.
Add 1 only when displaying a page to users.
"""

import json
from pathlib import Path

import pymupdf


def extract_pages(pdf_path: Path) -> list[dict]:
    doc_name = pdf_path.stem
    with pymupdf.open(pdf_path) as pdf:
        return [
            {"doc_name": doc_name, "page": i, "text": page.get_text("text")}
            for i, page in enumerate(pdf)
        ]


def write_pages(pages: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def read_pages(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
