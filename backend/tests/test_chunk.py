import re

import pytest

from app.config import PAGES_DIR, PROCESSED_DIR
from app.ingest.chunk import ChunkConfig, chunk_pages, window_bounds

META = {"doc_name": "TEST_2020_10K", "company": "TEST", "period": "FY2020", "year": 2020,
        "quarter": None, "filing_type": "10-K", "sector": None}


class WordTokenizer:
    """Stand-in for bge-m3: one token per whitespace-separated word, with char offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


@pytest.mark.parametrize("n", [1, 799, 800, 801, 1000, 1500, 2345, 10_000])
def test_windows_cover_page_within_size_and_overlap(n):
    wins = window_bounds(n, 800, 100)
    assert wins[0][0] == 0 and wins[-1][1] == n
    assert all(0 < e - s <= 800 for s, e in wins)
    for (s1, e1), (s2, e2) in zip(wins, wins[1:]):
        assert s1 < s2 and 98 <= e1 - s2 <= 102  # neighbours share ~100 tokens
    lengths = {e - s for s, e in wins}
    assert max(lengths) - min(lengths) <= 1  # equal windows, no tiny leftover


def test_short_page_is_one_chunk_and_long_page_splits_evenly():
    assert window_bounds(800, 800, 100) == [(0, 800)]
    assert window_bounds(1000, 800, 100) == [(0, 550), (450, 1000)]
    assert window_bounds(0, 800, 100) == []


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        ChunkConfig(size=100, overlap=100)


def test_chunks_stay_on_their_page_and_keep_exact_text():
    pages = [
        {"doc_name": "TEST_2020_10K", "page": 0, "text": words(300, "a")},
        {"doc_name": "TEST_2020_10K", "page": 1, "text": "   \n "},  # empty page: skipped
        {"doc_name": "TEST_2020_10K", "page": 2, "text": words(1000, "c")},
    ]
    chunks = chunk_pages(pages, META, ChunkConfig(), WordTokenizer())

    assert [c["page"] for c in chunks] == [0, 2, 2]
    assert [c["n_tokens"] for c in chunks] == [300, 550, 550]
    assert chunks[0]["text"] == pages[0]["text"]
    for c in chunks:
        assert c["text"] in pages[c["page"]]["text"]  # cut from the page, never rewritten
        assert len(c["text"].split()) == c["n_tokens"]
    assert chunks[1]["text"].startswith("c0 ") and chunks[2]["text"].endswith(" c999")
    assert chunks[1]["text"].split()[-100:] == chunks[2]["text"].split()[:100]  # 100-token overlap
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_chunk_has_interface_fields():
    chunk = chunk_pages([{"doc_name": "TEST_2020_10K", "page": 0, "text": "Revenue was $5 million."}],
                        META, ChunkConfig(), WordTokenizer())[0]
    for field in ["doc_name", "company", "period", "filing_type", "section", "page", "chunk_type", "text", "access_groups"]:
        assert field in chunk
    assert chunk["chunk_id"] == "TEST_2020_10K::fixed_800_100::0000"


@pytest.mark.data
@pytest.mark.skipif(not (PAGES_DIR / "3M_2018_10K.jsonl").exists(), reason="run parse_pdfs first")
def test_real_filing_with_bge_m3_tokenizer():
    pytest.importorskip("transformers")
    from app.dataset import read_jsonl
    from app.ingest.chunk import load_tokenizer
    from app.ingest.parse_pdf import read_pages

    try:
        tok = load_tokenizer()
    except OSError:
        pytest.skip("bge-m3 tokenizer not downloaded")
    meta = next(d for d in read_jsonl(PROCESSED_DIR / "documents.jsonl") if d["doc_name"] == "3M_2018_10K")
    pages = read_pages(PAGES_DIR / "3M_2018_10K.jsonl")
    chunks = chunk_pages(pages, meta, ChunkConfig(), tok)

    assert all(c["n_tokens"] <= 800 for c in chunks)
    assert all(c["text"] in pages[c["page"]]["text"] for c in chunks)
    pages_with_text = {p["page"] for p in pages if p["text"].strip()}
    assert {c["page"] for c in chunks} == pages_with_text  # every page with text is covered
    # re-tokenizing the cut text gives (about) the counted tokens and fits bge-m3's limit
    assert all(len(tok(c["text"], add_special_tokens=False)["input_ids"]) <= 810 for c in chunks)
