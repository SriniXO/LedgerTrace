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

Section chunking (A4.2, ``kind="section"``) keeps the same page-bounded windows but also:
- cuts at section headings ("Item 7. ...") and tags every chunk with its section;
- makes each table (A4.1, from data/processed/tables/) its own ``chunk_type="table"`` chunk: caption,
  header row, then rows as "label | 2018 | 2017"; a table over ``size`` tokens is split by rows with
  the caption and header repeated on every piece. Text outside tables is windowed as before; text
  pieces under ``MIN_TEXT_TOKENS`` (page numbers, "Table of Contents") are dropped when the page has
  other chunks. A page with no table and no heading gives exactly the fixed-size chunks, so their
  cached vectors are reused.
``prefix=True`` (A4.3) starts every chunk with "[3M | 10-K | FY2018 | Item 8. Financial ...]".

Output records follow the Chunk interface in docs/TODO.md:
    doc_name, company, period, filing_type, section, page, chunk_type, text, access_groups
plus chunk_id, chunker, n_tokens, year, quarter and sector.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

from app.ingest.sections import split_sections
from app.ingest.tables import render_rows

TOKENIZER_NAME = "BAAI/bge-m3"
KINDS = ("fixed", "section")
MIN_TEXT_TOKENS = 20


@dataclass(frozen=True)
class ChunkConfig:
    size: int = 800
    overlap: int = 100
    tokenizer: str = TOKENIZER_NAME
    kind: str = "fixed"  # "fixed" (A2.1) or "section" (A4.1 + A4.2)
    prefix: bool = False  # contextual prefix on every chunk (A4.3)

    def __post_init__(self):
        if self.size <= 0 or not 0 <= self.overlap < self.size:
            raise ValueError(f"need size > 0 and 0 <= overlap < size, got size={self.size} overlap={self.overlap}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.size}_{self.overlap}" + ("_prefix" if self.prefix else "")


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


def chunk_pages(pages: list[dict], meta: dict, cfg: ChunkConfig = ChunkConfig(), tokenizer=None,
                tables: dict[int, list[dict]] | None = None) -> list[dict]:
    """Split one filing into chunks.

    ``pages``: records from ``parse_pdf.read_pages`` ({doc_name, page, text}).
    ``meta``: the filing's row from data/processed/documents.jsonl.
    ``tables``: for ``kind="section"``, page number -> items from data/processed/tables/ (A4.1).
    """
    tokenizer = tokenizer or load_tokenizer(cfg.tokenizer)
    chunks = []
    if cfg.kind == "fixed":
        for p in pages:
            for text, n in _windows(p["text"], cfg, tokenizer):
                chunks.append(_record(meta, p["page"], text, n, cfg, len(chunks)))
    else:
        section = None
        for p in pages:
            pieces, section = _page_pieces(p, (tables or {}).get(p["page"]), section, meta.get("filing_type"))
            page_chunks = []
            for sec, kind, content in pieces:
                if kind == "table":
                    page_chunks += [(sec, "table", t, n) for t, n in _table_chunks(content, cfg, tokenizer)]
                else:
                    page_chunks += [(sec, "text", t, n) for t, n in _windows(content, cfg, tokenizer)]
            if any(n >= MIN_TEXT_TOKENS or kind == "table" for _, kind, _, n in page_chunks):
                page_chunks = [c for c in page_chunks if c[1] == "table" or c[3] >= MIN_TEXT_TOKENS]
            for sec, kind, text, n in page_chunks:
                chunks.append(_record(meta, p["page"], text, n, cfg, len(chunks), section=sec, chunk_type=kind))
    if cfg.prefix:
        for c in chunks:
            label = context_prefix(meta, c["section"])
            c["text"] = f"{label}\n{c['text']}"
            c["n_tokens"] += len(token_spans(tokenizer, label))
    return chunks


def context_prefix(meta: dict, section: str | None) -> str:
    parts = [meta["company"], meta["filing_type"], meta["period"]] + ([section] if section else [])
    return "[" + " | ".join(str(p) for p in parts if p) + "]"


def _windows(text: str, cfg: ChunkConfig, tokenizer) -> list[tuple[str, int]]:
    spans = token_spans(tokenizer, text)
    return [(text[spans[s][0] : spans[e - 1][1]], e - s) for s, e in window_bounds(len(spans), cfg.size, cfg.overlap)]


def _page_pieces(page: dict, items: list[dict] | None, section: str | None, filing_type: str | None):
    """[(section, "text" | "table", text or table item), ...] for one page, and the section at its end."""
    if items is None:
        parts, section = split_sections(page["text"], section, filing_type)
        return [(s, "text", t) for s, t in parts], section
    pieces, buffer = [], []

    def flush():
        nonlocal section
        if buffer:
            parts, section = split_sections("\n".join(buffer), section, filing_type)
            pieces.extend((s, "text", t) for s, t in parts)
            buffer.clear()

    for it in items:
        if it["type"] == "text":
            buffer.append(it["text"])
        else:
            flush()
            pieces.append((section, "table", it))
    flush()
    return pieces, section


def _table_chunks(table: dict, cfg: ChunkConfig, tokenizer) -> list[tuple[str, int]]:
    """Caption + header row + as many rows as fit in ``cfg.size`` tokens; header repeated on each piece."""
    lines = render_rows(table["rows"])
    head = ([table["caption"]] if table.get("caption") else []) + lines[:1]
    head_n = sum(len(token_spans(tokenizer, h)) + 1 for h in head)
    out, body, n = [], [], head_n
    for line in lines[1:]:
        k = len(token_spans(tokenizer, line)) + 1
        if body and n + k > cfg.size:
            out.append(("\n".join(head + body), n))
            body, n = [], head_n
        body.append(line)
        n += k
    if body or not out:
        out.append(("\n".join(head + body), n))
    return out


def _record(meta: dict, page: int, text: str, n_tokens: int, cfg: ChunkConfig, index: int,
            section: str | None = None, chunk_type: str = "text") -> dict:
    return {
        "chunk_id": f"{meta['doc_name']}::{cfg.name}::{index:04d}",
        "doc_name": meta["doc_name"],
        "company": meta["company"],
        "period": meta["period"],
        "year": meta["year"],
        "quarter": meta["quarter"],
        "filing_type": meta["filing_type"],
        "sector": meta.get("sector"),
        "section": section,  # None for fixed-size chunks and for text before any heading
        "page": page,  # zero-based, like FinanceBench's evidence_page_num
        "chunk_type": chunk_type,  # "text" or "table"
        "chunker": cfg.name,
        "n_tokens": n_tokens,
        "text": text,
        "access_groups": [],  # empty = unrestricted; access control is undecided (after v1)
    }
