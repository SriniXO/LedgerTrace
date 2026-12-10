"""Download FinanceBench question/document files and the filings the 150 questions need.

Usage (from backend/):  python -m scripts.download_data [--all-pdfs]
"""

import argparse
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

from app.config import DOCUMENTS_FILE, FINANCEBENCH_RAW_URL, PDF_DIR, QUESTIONS_FILE
from app.dataset import load_documents, load_questions, required_doc_names


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 16):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-pdfs", action="store_true", help="download all 368 filings, not just the 84 needed")
    args = parser.parse_args()

    for path in (QUESTIONS_FILE, DOCUMENTS_FILE):
        download(f"{FINANCEBENCH_RAW_URL}/data/{path.name}", path)
        print(f"ok  {path.name}")

    questions = load_questions()
    names = sorted(load_documents()) if args.all_pdfs else sorted(required_doc_names(questions))
    print(f"downloading {len(names)} PDFs to {PDF_DIR} ...")

    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(download, f"{FINANCEBENCH_RAW_URL}/pdfs/{quote(n)}.pdf", PDF_DIR / f"{n}.pdf"): n
            for n in names
        }
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # report and continue; rerun to retry
                failed.append(name)
                print(f"FAIL {name}: {exc}", file=sys.stderr)
            if i % 10 == 0 or i == len(names):
                print(f"  {i}/{len(names)}")

    print(f"done: {len(names) - len(failed)} ok, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
