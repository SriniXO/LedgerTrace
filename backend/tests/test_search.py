import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.retrieval.embed import DIM, EmbeddingCache, normalize
from app.retrieval.index import collection_name, create_collection, index_chunks
from app.retrieval.search import retrieval_config, retrieve, retrieve_batch
from tests.test_index import make_chunks

INTERFACE = ["doc_name", "company", "period", "filing_type", "section", "page", "chunk_type", "text", "access_groups"]


class FakeModel:
    """Maps a question to a known chunk vector: 'q3' -> chunk 3's vector."""

    def __init__(self, vecs):
        self.vecs = vecs

    def embed_documents(self, texts):
        return [self.vecs[int(t[1:])] for t in texts]


@pytest.fixture
def setup(tmp_path):
    client = QdrantClient(":memory:")
    chunks = make_chunks(12)
    vecs = normalize(np.random.default_rng(1).normal(size=(12, DIM)).astype(np.float32))
    cache = EmbeddingCache(root=tmp_path / "chunks")
    cache.add([c["text"] for c in chunks], vecs)
    create_collection(client, collection_name("fixed_800_100"))
    index_chunks(client, collection_name("fixed_800_100"), chunks, cache)
    return client, chunks, vecs, tmp_path


def test_retrieve_returns_top_k_best_first_with_interface_fields(setup):
    client, chunks, vecs, _ = setup
    res = retrieve("ignored", {"retrieval": {"top_k": 5}}, client, query_vector=vecs[7])
    assert len(res) == 5
    assert res[0]["chunk_id"] == chunks[7]["chunk_id"] and res[0]["rank"] == 1
    assert abs(res[0]["score"] - 1.0) < 1e-4
    assert [r["rank"] for r in res] == [1, 2, 3, 4, 5]
    assert all(a["score"] >= b["score"] for a, b in zip(res, res[1:]))
    for field in INTERFACE:
        assert field in res[0]


def test_top_k_and_section_only_config(setup):
    client, _, vecs, _ = setup
    assert len(retrieve("x", {"top_k": 3}, client, query_vector=vecs[0])) == 3
    assert len(retrieve("x", None, client, query_vector=vecs[0])) == 5  # defaults


def test_retrieve_batch_embeds_and_caches_questions(setup, monkeypatch):
    client, chunks, vecs, tmp_path = setup
    import app.retrieval.embed as embed

    monkeypatch.setattr(embed, "load_model", lambda *a, **k: FakeModel(vecs))
    qcache = EmbeddingCache(root=tmp_path / "queries")
    res = retrieve_batch(["q2", "q9"], {"retrieval": {}}, client, query_cache=qcache)
    assert [r[0]["chunk_id"] for r in res] == [chunks[2]["chunk_id"], chunks[9]["chunk_id"]]
    assert len(list(qcache.dir.glob("shard_*.npz"))) == 1  # one shard for the whole batch
    assert qcache.has("q2") and qcache.has("q9")


@pytest.mark.parametrize("bad, err", [
    ({"bm25": True}, NotImplementedError),
    ({"reranker": True}, NotImplementedError),
    ({"metadata_filter": True}, NotImplementedError),
    ({"contextual_prefix": True}, NotImplementedError),
    ({"dense": False}, ValueError),
    ({"top_k": 0}, ValueError),
    ({"topk": 5}, ValueError),  # typo must not be silently ignored
])
def test_config_rejects_unbuilt_or_wrong_options(bad, err):
    with pytest.raises(err):
        retrieval_config({"retrieval": bad})


def test_config_defaults():
    rc = retrieval_config({"llm": {"model": "x"}, "retrieval": {"chunking": "fixed_800_100"}})
    assert rc["top_k"] == 5 and rc["dense"] and not rc["bm25"]


def test_accepts_rshd123_row1_config():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "eval/configs/01_dense_fixed.yaml").read_text())
    rc = retrieval_config(cfg["retrieval"])  # run_eval passes the retrieval section
    assert rc["chunking"] == "fixed_800_100" and rc["top_k"] == 5


def test_package_level_import():
    from app.retrieval import retrieve as r
    assert r is retrieve
