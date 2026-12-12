"""Table extraction (A4.1): tables come out whole, as rows, instead of PyMuPDF's scrambled page text.

Uses PyMuPDF's ``page.find_tables()`` rather than Docling: same idea (detect the table, read its
cells), no extra packages, and ~0.3 s a page on CPU, so all 12,013 pages take about an hour instead
of several. Each page with tables becomes an ordered list of items, top to bottom:

    {"type": "text",  "y0": ..., "text": "..."}                          # text outside every table
    {"type": "table", "y0": ..., "caption": "...", "rows": [[cell, ...], ...]}

Cells are cleaned: empty cells and lone "$" dropped, a lone "%" or ")" glued to the cell before,
bold markers and line breaks removed. ``caption`` is the few lines just above the table (usually
its title, e.g. "Consolidated Statement of Cash Flows").
"""

import re

import pymupdf

MIN_ROWS, MIN_COLS = 2, 2
CAPTION_HEIGHT = 60  # points above the table searched for its title
_SPACES = re.compile(r"\s+")


def clean_row(cells: list[str | None]) -> list[str]:
    out: list[str] = []
    for cell in cells:
        c = _SPACES.sub(" ", (cell or "").replace("**", "")).strip()
        if not c or c == "$":
            continue
        if c in {"%", ")", ")%"} and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def page_items(page: pymupdf.Page) -> list[dict] | None:
    """Text and table items of one page, top to bottom; None if the page has no table."""
    tables = []
    for tb in page.find_tables().tables:
        rows = [r for r in (clean_row(row) for row in tb.extract()) if r]
        if len(rows) >= MIN_ROWS and max(len(r) for r in rows) >= MIN_COLS:
            tables.append((pymupdf.Rect(tb.bbox), rows))
    if not tables:
        return None

    items = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        block = pymupdf.Rect(x0, y0, x1, y1)
        if text.strip() and not any(block.intersects(rect) for rect, _ in tables):
            items.append({"type": "text", "y0": round(y0, 1), "text": text.strip()})
    for rect, rows in tables:
        above = pymupdf.Rect(0, max(rect.y0 - CAPTION_HEIGHT, 0), page.rect.width, rect.y0)
        lines = [ln.strip() for ln in page.get_text("text", clip=above).splitlines() if ln.strip()]
        items.append({"type": "table", "y0": round(rect.y0, 1), "caption": " ".join(lines[-3:]), "rows": rows})
    return sorted(items, key=lambda it: it["y0"])


def render_rows(rows: list[list[str]]) -> list[str]:
    return [" | ".join(r) for r in rows]
