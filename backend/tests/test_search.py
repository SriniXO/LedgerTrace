import pytest
from qdrant_client import QdrantClient

from app.retrieval import bm25, filters, rerank, search
from app.retrieval.index import collection_name, create_collection, index_chunks
from tests.test_index import filled_cache, make_chunks


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    client = QdrantClient(":memory:")
    chunks = make_chunks(10)
    chunks[7]["text"] = "capital expenditure purchases of property plant and equipment"
    cache, vecs = filled_cache(tmp_path, chunks)
    create_collection(client, collection_name("fixed_800_100"))
    index_chunks(client, collection_name("fixed_800_100"), chunks, cache)
    monkeypatch.setattr(search, "_client", lambda: client)
    # question "3 ..." -> chunk 3's vector, so dense search puts chunk 3 first
    monkeypatch.setattr(search, "_query_vector", lambda q: tuple(vecs[int(q.split()[0])].tolist()))
    return chunks


def test_dense_returns_payload_and_score_best_first(indexed):
    out = search.retrieve("3", {"chunking": "fixed_800_100", "dense": True, "top_k": 5})
    assert len(out) == 5
    assert out[0]["chunk_id"] == indexed[3]["chunk_id"] and out[0]["page"] == 3 and out[0]["text"]
    assert abs(out[0]["score"] - 1.0) < 1e-4
    assert [c["score"] for c in out] == sorted((c["score"] for c in out), reverse=True)


def test_top_k_and_defaults(indexed):
    assert len(search.retrieve("1", {"top_k": 2})) == 2
    assert len(search.retrieve("1")) == 5


def test_bm25_alone_finds_the_keyword_chunk(indexed):
    out = search.retrieve("1 capital expenditure", {"dense": False, "bm25": True, "top_k": 3})
    assert out[0]["chunk_id"] == indexed[7]["chunk_id"]


def test_hybrid_fuses_both_lists(indexed):
    out = search.retrieve("3 capital expenditure", {"dense": True, "bm25": True, "top_k": 2})
    assert {c["chunk_id"] for c in out} == {indexed[3]["chunk_id"], indexed[7]["chunk_id"]}


def test_metadata_filter_limits_docs(indexed, monkeypatch):
    monkeypatch.setattr(search.qfilters, "filter_docs", lambda q: ["OTHER_2021_10K"])
    out = search.retrieve("3", {"metadata_filter": True, "top_k": 10})
    assert out and all(c["doc_name"] == "OTHER_2021_10K" for c in out)


def test_reranker_reorders_candidates(indexed, monkeypatch, tmp_path):
    class FakeModel:  # prefers the keyword chunk
        def predict(self, pairs, batch_size=4):
            return [1.0 if "capital" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(rerank, "CACHE_DIR", tmp_path / "rerank")
    monkeypatch.setattr(rerank, "load_model", lambda: FakeModel())
    out = search.retrieve("3", {"reranker": True, "top_k": 2, "rerank_candidates": 10})
    assert out[0]["chunk_id"] == indexed[7]["chunk_id"] and out[0]["score"] == 1.0
    # second call comes from the disk cache (a model that raises is never used)
    monkeypatch.setattr(rerank, "load_model", lambda: (_ for _ in ()).throw(AssertionError("cache missed")))
    assert search.retrieve("3", {"reranker": True, "top_k": 2, "rerank_candidates": 10}) == out


def test_no_search_list_raises(indexed):
    with pytest.raises(ValueError):
        search.retrieve("1", {"dense": False})


def test_contextual_prefix_picks_the_prefix_collection(indexed, monkeypatch):
    seen = []
    monkeypatch.setattr(search, "_search", lambda collection, *a: seen.append(collection) or [])
    search.retrieve("1", {"chunking": "section_800_100", "contextual_prefix": True})
    assert seen == ["chunks_section_800_100_prefix"]


def test_rrf():
    a = [{"chunk_id": "x"}, {"chunk_id": "y"}]
    b = [{"chunk_id": "y"}, {"chunk_id": "z"}]
    out = search.rrf([a, b])
    assert [c["chunk_id"] for c in out] == ["y", "x", "z"]
    assert out[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_vectors():
    assert bm25.tokenize("What is the FY2018 CapEx of 3M?") == ["2018", "capex", "3m"]
    q = bm25.query_vector("capex capex 3m")
    assert len(q.indices) == 2 and q.values == [1.0, 1.0]
    short, long = bm25.doc_vector("capex", 1.0), bm25.doc_vector("capex " + "word " * 9, 1.0)
    w_short = dict(zip(short.indices, short.values))[bm25.term_id("capex")]
    w_long = dict(zip(long.indices, long.values))[bm25.term_id("capex")]
    assert w_short > w_long  # same term count, longer chunk -> lower weight


DOCS = [
    {"doc_name": "3M_2018_10K", "company": "3M", "year": 2018, "quarter": None},
    {"doc_name": "3M_2022_10K", "company": "3M", "year": 2022, "quarter": None},
    {"doc_name": "3M_2023Q2_10Q", "company": "3M", "year": 2023, "quarter": 2},
    {"doc_name": "PFIZER_2021_10K", "company": "Pfizer", "year": 2021, "quarter": None},
    {"doc_name": "JOHNSON_JOHNSON_2022_10K", "company": "Johnson & Johnson", "year": 2022, "quarter": None},
    {"doc_name": "BLOCK_2022_10K", "company": "Block", "year": 2022, "quarter": None},
]


@pytest.mark.parametrize("question,expected", [
    ("What is the FY2018 capex for 3M?", ["3M_2018_10K"]),
    ("Is 3M capital-intensive based on FY22 data?", ["3M_2022_10K"]),
    ("Does 3M have a healthy quick ratio for Q2 of FY2023?", ["3M_2023Q2_10Q"]),
    ("3M 3 year average capex FY2016 - FY2018", ["3M_2018_10K"]),           # latest year mentioned
    ("Did Pfizer's net income jump in 2019?", ["PFIZER_2021_10K"]),          # no 2019 filing: next later one
    ("How much has JnJ grown in FY2022?", ["JOHNSON_JOHNSON_2022_10K"]),     # alias
    ("Who are 3M's main customers?", ["3M_2018_10K", "3M_2022_10K", "3M_2023Q2_10Q"]),  # no period
    ("What was Block's revenue in FY2022?", ["BLOCK_2022_10K"]),
    ("Which block of shares was sold?", None),                              # ordinary word, no company
    ("What is the revenue in FY2022?", None),                               # no company: no filter
])
def test_filter_docs(monkeypatch, question, expected):
    monkeypatch.setattr(filters, "_documents", lambda: DOCS)
    assert filters.filter_docs(question) == expected


def test_aliases_do_not_match_inside_words():
    assert filters.companies("Sales and AMD-like margins") == ["AMD"]  # "aes" inside "sales" is not AES


# --- agent support (A5.1, A5.2) ---

def test_explicit_filters_work_without_metadata_filter(indexed):
    out = search.retrieve("3", {"top_k": 10}, filters={"doc_names": ["OTHER_2021_10K"]})
    assert out and all(c["doc_name"] == "OTHER_2021_10K" for c in out)


def test_router_filters_by_company_and_year(indexed, monkeypatch):
    monkeypatch.setattr(filters, "_documents", lambda: [
        {"doc_name": "OTHER_2021_10K", "company": "OTHER", "year": 2021, "quarter": None},
        {"doc_name": "TEST_2020_10K", "company": "TEST", "year": 2020, "quarter": None}])
    out = search.retrieve("3", {"top_k": 10}, filters={"company": "TEST", "years": [2020]})
    assert out and all(c["doc_name"] == "TEST_2020_10K" for c in out)


def test_exclude_skips_seen_chunks(indexed):
    first = search.retrieve("3", {"top_k": 3})
    again = search.retrieve("3", {"top_k": 3}, exclude=[c["chunk_id"] for c in first])
    assert len(again) == 3 and not {c["chunk_id"] for c in first} & {c["chunk_id"] for c in again}


def test_retrieve_many_interleaves_and_dedupes(indexed):
    out = search.retrieve_many(["3", "5", "3"], {"top_k": 2})
    ids = [c["chunk_id"] for c in out]
    assert ids[:2] == [indexed[3]["chunk_id"], indexed[5]["chunk_id"]]  # best of each sub-query first
    assert len(ids) == len(set(ids)) <= 6


def test_retry_rewrites_keeps_filter_and_skips_seen(indexed, monkeypatch):
    from app.retrieval import rewrite

    class Result:
        text = '\n"5 capital expenditure"\n'

    monkeypatch.setattr(rewrite, "complete", lambda *a, **k: Result())
    assert rewrite.rewrite_query("anything") == "5 capital expenditure"
    out = rewrite.retrieve_retry("3", {"top_k": 3}, seen=[indexed[5]["chunk_id"]],
                                 filters={"doc_names": ["TEST_2020_10K"]})
    assert out and all(c["doc_name"] == "TEST_2020_10K" for c in out)  # chunk 5 is TEST
    assert indexed[5]["chunk_id"] not in {c["chunk_id"] for c in out}


def test_failed_rewrite_falls_back_to_question(monkeypatch):
    from app.retrieval import rewrite

    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr(rewrite, "complete", boom)
    assert rewrite.rewrite_query("What is 3M's FY2018 capex?") == "What is 3M's FY2018 capex?"
