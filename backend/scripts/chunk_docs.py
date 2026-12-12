"""Chunk every parsed filing into data/processed/chunks/{chunker}.jsonl (one chunk per line).

Needs data/processed/ from `python -m scripts.parse_pdfs`; ``--kind section`` also needs
data/processed/tables/ from `python -m scripts.extract_tables`.

Usage (from backend/):  python -m scripts.chunk_docs [--size 800] [--overlap 100] [--kind fixed|section] [--prefix] [--force]
    fixed_800_100           row 1-4 (default)
    section_800_100         row 5: --kind section
    section_800_100_prefix  row 6: --kind section --prefix
"""

import argparse
import json
import statistics
import sys

from app.config import PAGES_DIR, PROCESSED_DIR
from app.dataset import read_jsonl
from app.ingest.chunk import ChunkConfig, chunk_pages, load_tokenizer
from app.ingest.parse_pdf import read_pages
from scripts.extract_tables import TABLES_DIR

CHUNKS_DIR = PROCESSED_DIR / "chunks"


def load_tables(doc_name: str) -> dict[int, list[dict]]:
    return {r["page"]: r["items"] for r in read_jsonl(TABLES_DIR / f"{doc_name}.jsonl")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=800, help="max tokens per chunk (bge-m3 tokenizer)")
    parser.add_argument("--overlap", type=int, default=100, help="tokens shared by neighbouring chunks on a page")
    parser.add_argument("--kind", default="fixed", choices=["fixed", "section"], help="section = tables + section headings")
    parser.add_argument("--prefix", action="store_true", help="contextual prefix on every chunk")
    parser.add_argument("--force", action="store_true", help="overwrite an existing chunk file")
    args = parser.parse_args()

    cfg = ChunkConfig(size=args.size, overlap=args.overlap, kind=args.kind, prefix=args.prefix)
    out = CHUNKS_DIR / f"{cfg.name}.jsonl"
    docs_file = PROCESSED_DIR / "documents.jsonl"
    if not docs_file.exists():
        print("data/processed/documents.jsonl missing; run `python -m scripts.parse_pdfs` first", file=sys.stderr)
        return 1
    if out.exists() and not args.force:
        print(f"{out} exists; pass --force to rebuild", file=sys.stderr)
        return 1

    docs = read_jsonl(docs_file)
    if cfg.kind == "section":
        missing = [d["doc_name"] for d in docs if not (TABLES_DIR / f"{d['doc_name']}.jsonl").exists()]
        if missing:
            print(f"{len(missing)} filings have no tables file; run `python -m scripts.extract_tables` first", file=sys.stderr)
            return 1
    tokenizer = load_tokenizer(cfg.tokenizer)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.part")
    sizes = []
    with open(tmp, "w", encoding="utf-8") as f:
        for i, meta in enumerate(docs, 1):
            tables = load_tables(meta["doc_name"]) if cfg.kind == "section" else None
            chunks = chunk_pages(read_pages(PAGES_DIR / f"{meta['doc_name']}.jsonl"), meta, cfg, tokenizer, tables)
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            sizes.extend(c["n_tokens"] for c in chunks)
            if i % 10 == 0 or i == len(docs):
                print(f"  {i}/{len(docs)} filings, {len(sizes)} chunks")
    tmp.replace(out)

    print(
        f"wrote {len(sizes)} chunks from {len(docs)} filings to {out}\n"
        f"tokens per chunk: mean {statistics.mean(sizes):.0f}, median {statistics.median(sizes):.0f}, "
        f"min {min(sizes)}, max {max(sizes)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
