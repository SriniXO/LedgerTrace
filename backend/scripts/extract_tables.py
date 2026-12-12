"""Extract tables from every filing once (A4.1) into data/processed/tables/{doc_name}.jsonl.

One line per page that has a table: {"page": n, "items": [...]} (see app/ingest/tables.py).
Resumable: filings already done are skipped (pass --force to redo). ~0.3 s a page on CPU.

Usage (from backend/):  python -m scripts.extract_tables [--workers 4] [--force]
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pymupdf

from app.config import PDF_DIR, PROCESSED_DIR
from app.dataset import read_jsonl
from app.ingest.tables import page_items

TABLES_DIR = PROCESSED_DIR / "tables"


def extract(doc_name: str) -> tuple[str, int, int]:
    out = TABLES_DIR / f"{doc_name}.jsonl"
    tmp = out.with_suffix(".jsonl.part")
    pages = tables = 0
    with pymupdf.open(PDF_DIR / f"{doc_name}.pdf") as pdf, open(tmp, "w", encoding="utf-8") as f:
        for i, page in enumerate(pdf):
            items = page_items(page)
            if items:
                pages += 1
                tables += sum(it["type"] == "table" for it in items)
                f.write(json.dumps({"page": i, "items": items}, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return doc_name, pages, tables


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    docs = [d["doc_name"] for d in read_jsonl(PROCESSED_DIR / "documents.jsonl")]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in docs if args.force or not (TABLES_DIR / f"{d}.jsonl").exists()]
    print(f"{len(docs) - len(todo)} filings already done, {len(todo)} to go")
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(extract, d) for d in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            name, pages, tables = fut.result()
            print(f"  [{n}/{len(todo)}] {name}: {tables} tables on {pages} pages ({time.time() - start:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
