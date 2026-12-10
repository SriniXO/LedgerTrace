"""Project paths and settings loaded from the environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = DATA_DIR / "pdfs"
SPLITS_DIR = DATA_DIR / "splits"
PROCESSED_DIR = DATA_DIR / "processed"
PAGES_DIR = PROCESSED_DIR / "pages"

QUESTIONS_FILE = RAW_DIR / "financebench_open_source.jsonl"
DOCUMENTS_FILE = RAW_DIR / "financebench_document_information.jsonl"

FINANCEBENCH_RAW_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # "anthropic" or "openai"
