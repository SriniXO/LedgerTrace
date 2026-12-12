"""Section headings, tables and contextual prefixes (A4.1-A4.3)."""

import pytest

from app.ingest.chunk import ChunkConfig, chunk_pages, context_prefix
from app.ingest.sections import heading, split_sections
from app.ingest.tables import clean_row
from tests.test_chunk import META, WordTokenizer, words

SECTION = ChunkConfig(size=50, overlap=10, kind="section")
FIXED = ChunkConfig(size=50, overlap=10)


@pytest.mark.parametrize("line,expected", [
    ("Item 7. Management's Discussion and Analysis", "Item 7. Management's Discussion and Analysis"),
    ("ITEM 1A. RISK FACTORS", "Item 1A. RISK FACTORS"),
    ("Item 8.", "Item 8. Financial Statements and Supplementary Data"),  # 10-K: standard title
    ("Item 2.02 Results of Operations and Financial Condition", "Item 2.02. Results of Operations and Financial Condition"),
    ("Item 8 of this report contains the statements", None),  # running text, not a heading
    ("The Item 7 discussion", None),
    ("Item 7. " + "x" * 200, None),  # too long for a heading
])
def test_heading(line, expected):
    assert heading(line, "10-K") == expected


def test_split_sections_carries_section_and_ignores_table_of_contents():
    text = "intro words\nItem 7. MD&A\nrevenue grew\nItem 8. Financial Statements\nbalance sheet\n"
    pieces, end = split_sections(text, "Item 6. Selected", "10-K")
    assert [s for s, _ in pieces] == ["Item 6. Selected", "Item 7. MD&A", "Item 8. Financial Statements"]
    assert end == "Item 8. Financial Statements" and "".join(p for _, p in pieces) == text
    toc = "Item 1. Business 3\nItem 1A. Risk Factors 9\nItem 7. MD&A 30\n"
    assert split_sections(toc, None, "10-K") == ([(None, toc)], None)


def test_clean_row():
    assert clean_row(["Net income", "$", "**5,363**", None, "", "12.5", "%", "(370", ")"]) == \
        ["Net income", "5,363", "12.5%", "(370)"]


def test_section_chunks_equal_fixed_chunks_on_plain_pages():
    pages = [{"page": 0, "text": words(120)}, {"page": 1, "text": words(30)}]
    tok = WordTokenizer()
    strip = lambda cs: [(c["page"], c["text"], c["n_tokens"]) for c in cs]  # noqa: E731
    assert strip(chunk_pages(pages, META, SECTION, tok)) == strip(chunk_pages(pages, META, FIXED, tok))


def test_sections_and_tables():
    table = {"type": "table", "y0": 50, "caption": "Consolidated Statement of Cash Flows",
             "rows": [["(Millions)", "2018", "2017"]] + [[f"line{i}", str(i), str(i + 1)] for i in range(30)]}
    tables = {1: [{"type": "text", "y0": 10, "text": "Item 8. Financial Statements\n" + words(25, "t")}, table,
                  {"type": "text", "y0": 900, "text": "60"}]}
    pages = [{"page": 0, "text": "Item 7. MD&A\n" + words(30)}, {"page": 1, "text": "ignored: tables file wins"}]
    chunks = chunk_pages(pages, META, SECTION, WordTokenizer(), tables)

    assert chunks[0]["section"] == "Item 7. MD&A" and chunks[0]["chunk_type"] == "text"
    table_chunks = [c for c in chunks if c["chunk_type"] == "table"]
    assert len(table_chunks) >= 2  # 31 rows do not fit in 50 tokens
    for c in table_chunks:  # caption and header repeated on every piece
        assert c["section"] == "Item 8. Financial Statements" and c["page"] == 1
        assert c["text"].startswith("Consolidated Statement of Cash Flows\n(Millions) | 2018 | 2017\n")
        assert c["n_tokens"] <= 50
    body = "".join(c["text"] for c in table_chunks)
    assert all(f"line{i} | {i} | {i + 1}" in body for i in range(30))  # no row lost
    assert not any(c["text"] == "60" for c in chunks)  # page number dropped
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert all(c["chunker"] == "section_50_10" for c in chunks)


def test_prefix():
    pages = [{"page": 0, "text": "Item 7. MD&A\n" + words(30)}]
    cfg = ChunkConfig(size=50, overlap=10, kind="section", prefix=True)
    c = chunk_pages(pages, META, cfg, WordTokenizer())[0]
    assert cfg.name == "section_50_10_prefix"
    assert c["text"].startswith("[TEST | 10-K | FY2020 | Item 7. MD&A]\nItem 7. MD&A")
    assert context_prefix(META, None) == "[TEST | 10-K | FY2020]"
