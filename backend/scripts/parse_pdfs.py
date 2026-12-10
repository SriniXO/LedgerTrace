"""Extract page text from every downloaded filing into data/processed/pages/{doc_name}.jsonl,
and write data/processed/documents.jsonl with normalized metadata for each filing.

Usage (from backend/):  python -m scripts.parse_pdfs [--force]
"""

import argparse
import json
import sys

from app.config import PAGES_DIR, PDF_DIR, PROCESSED_DIR
from app.dataset import load_documents, load_questions, required_doc_names
from app.ingest.metadata import build_meta
from app.ingest.parse_pdf import extract_pages, write_pages


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-parse files that were already parsed")
    args = parser.parse_args()

    doc_info = load_documents()
    names = sorted(required_doc_names(load_questions()))
    missing = [n for n in names if not (PDF_DIR / f"{n}.pdf").exists()]
    if missing:
        print(f"{len(missing)} PDFs missing; run `python -m scripts.download_data` first", file=sys.stderr)
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    total_pages = empty_pages = 0
    with open(PROCESSED_DIR / "documents.jsonl", "w", encoding="utf-8") as meta_out:
        for i, name in enumerate(names, 1):
            out = PAGES_DIR / f"{name}.jsonl"
            if args.force or not out.exists():
                write_pages(extract_pages(PDF_DIR / f"{name}.pdf"), out)
            with open(out, encoding="utf-8") as f:
                pages = [json.loads(line) for line in f]
            total_pages += len(pages)
            empty_pages += sum(not p["text"].strip() for p in pages)

            meta = build_meta(name, doc_info.get(name)).to_dict() | {"num_pages": len(pages)}
            meta_out.write(json.dumps(meta) + "\n")
            if i % 10 == 0 or i == len(names):
                print(f"  {i}/{len(names)}")

    print(f"parsed {len(names)} filings, {total_pages} pages ({empty_pages} with no text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
