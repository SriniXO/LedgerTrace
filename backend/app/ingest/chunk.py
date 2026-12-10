"""Fixed-size chunking (A2.1): page-bounded windows of at most 800 tokens, ~100 overlap.

Tokens are counted with the embedding model's own tokenizer (bge-m3), not tiktoken, so a
chunk's size is what the embedder sees (plus its 2 special tokens).

Chunks never cross a page break. FinanceBench marks evidence by page and an average filing
page is about as long as one chunk (~830 bge-m3 tokens), so page-crossing windows would make
almost every chunk ambiguous between two pages. Keeping chunks inside one page makes every
citation exact and page-level Recall@5 a plain yes/no.

- A page of at most ``size`` tokens is one chunk.
- A longer page is split into the fewest equal windows that fit ``size`` with ``overlap``
  tokens shared between neighbours (no tiny leftover chunk at the end of a page).
- Pages with no text are skipped.

Chunk text is cut from the page text at token boundaries (never decoded from token ids),
so it is exactly the filing's text.

Output records follow the Chunk interface in docs/TODO.md:
    doc_name, company, period, filing_type, section, page, chunk_type, text, access_groups
plus chunk_id, chunker, n_tokens, year, quarter and sector.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

TOKENIZER_NAME = "BAAI/bge-m3"


@dataclass(frozen=True)
class ChunkConfig:
    size: int = 800
    overlap: int = 100
    tokenizer: str = TOKENIZER_NAME

    def __post_init__(self):
        if self.size <= 0 or not 0 <= self.overlap < self.size:
            raise ValueError(f"need size > 0 and 0 <= overlap < size, got size={self.size} overlap={self.overlap}")

    @property
    def name(self) -> str:
        return f"fixed_{self.size}_{self.overlap}"


@lru_cache(maxsize=4)
def load_tokenizer(name: str = TOKENIZER_NAME):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.model_max_length = 10**9  # whole pages are tokenized at once; silence the length warning
    return tok


def token_spans(tokenizer, text: str) -> list[tuple[int, int]]:
    """Character span (start, end) of each token in ``text``, without special tokens."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(s, e) for s, e in enc["offset_mapping"] if e > s]


def window_bounds(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Token windows [start, end) covering ``n`` tokens: each at most ``size`` long,
    neighbours sharing ~``overlap`` tokens, all windows of (near) equal length."""
    if n <= 0:
        return []
    if n <= size:
        return [(0, n)]
    k = math.ceil((n - overlap) / (size - overlap))  # fewest windows that fit
    length = math.ceil((n + (k - 1) * overlap) / k)  # <= size by the choice of k
    starts = [round(i * (n - length) / (k - 1)) for i in range(k)]
    return [(s, s + length) for s in starts]


def chunk_pages(pages: list[dict], meta: dict, cfg: ChunkConfig = ChunkConfig(), tokenizer=None) -> list[dict]:
    """Split one filing into chunks.

    ``pages``: records from ``parse_pdf.read_pages`` ({doc_name, page, text}).
    ``meta``: the filing's row from data/processed/documents.jsonl.
    """
    tokenizer = tokenizer or load_tokenizer(cfg.tokenizer)
    chunks = []
    for p in pages:
        spans = token_spans(tokenizer, p["text"])
        for start, end in window_bounds(len(spans), cfg.size, cfg.overlap):
            text = p["text"][spans[start][0] : spans[end - 1][1]]
            chunks.append(_record(meta, p["page"], text, end - start, cfg, len(chunks)))
    return chunks


def _record(meta: dict, page: int, text: str, n_tokens: int, cfg: ChunkConfig, index: int) -> dict:
    return {
        "chunk_id": f"{meta['doc_name']}::{cfg.name}::{index:04d}",
        "doc_name": meta["doc_name"],
        "company": meta["company"],
        "period": meta["period"],
        "year": meta["year"],
        "quarter": meta["quarter"],
        "filing_type": meta["filing_type"],
        "sector": meta.get("sector"),
        "section": None,  # fixed-size chunks have no section; section chunking is A4.2
        "page": page,  # zero-based, like FinanceBench's evidence_page_num
        "chunk_type": "text",
        "chunker": cfg.name,
        "n_tokens": n_tokens,
        "text": text,
        "access_groups": [],  # empty = unrestricted; access control is undecided (after v1)
    }
