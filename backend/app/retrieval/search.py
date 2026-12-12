"""Retrieval: question -> top-k chunks from Qdrant, best first (A2.4, A3.1-A3.4, A5.1).

    retrieve(question, cfg) -> list[chunk]   # chunk = every payload field (doc_name, page, text, ...) + score

For the agent (A5.1):

    retrieve(question, cfg, filters={...}, exclude=[chunk_id, ...])
    retrieve_many([sub_query, ...], cfg, filters={...})     # multi-part questions

``filters`` (from the router) replaces the filters read from the question text, so it works even
when ``metadata_filter`` is off. Keys, all optional: ``doc_names`` (exact filings), or ``company``
(name or list, as in documents.jsonl, e.g. "Johnson & Johnson"), ``years`` (list of int) and
``quarter`` (1-4), resolved like the question filters (latest year, nearest later filing).
``exclude`` skips chunks already used (for the self-check retry, see rewrite.py).

``cfg`` is the ``retrieval:`` block of an eval config; each ablation row switches one key on:

    chunking: fixed_800_100   which collection (chunks_{chunking}); section_800_100 = tables + sections (row 5)
    contextual_prefix: false  use the chunks that start with "[company | type | period | section]" (row 6)
    dense: true               bge-m3 vector search
    bm25: false               BM25 keyword search; with dense, fused by RRF (row 2)
    reranker: false           bge-reranker-v2-m3 over the top ``rerank_candidates`` (row 3)
    metadata_filter: false    search only the filings of the company/period in the question (row 4)
    top_k: 5
    candidates: 50            per search list, before fusion / reranking
    rerank_candidates: 30

A config with neither dense nor bm25 raises instead of silently running another pipeline.
"""

from functools import lru_cache
from itertools import zip_longest

import numpy as np
from qdrant_client import models

from app.retrieval import bm25, rerank
from app.retrieval import filters as qfilters
from app.retrieval.embed import load_model, normalize
from app.retrieval.index import BM25, DENSE, collection_name, get_client, point_id

RRF_K = 60


@lru_cache(maxsize=1)
def _client():
    return get_client()


@lru_cache(maxsize=1024)
def _query_vector(question: str) -> tuple[float, ...]:
    """Same model and settings as the chunks (embed.py); kept in memory, not in the shared shard folder."""
    vec = np.array(load_model().embed_documents([question]), dtype=np.float32)
    return tuple(normalize(vec)[0].tolist())


def _search(collection: str, using: str, query, limit: int, flt) -> list[dict]:
    hits = _client().query_points(collection, query=query, using=using, limit=limit,
                                  query_filter=flt, with_payload=True).points
    return [{**h.payload, "score": h.score} for h in hits]


def rrf(lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists a chunk appears in."""
    fused: dict[str, dict] = {}
    for hits in lists:
        for rank, c in enumerate(hits, start=1):
            entry = fused.setdefault(c["chunk_id"], {**c, "score": 0.0})
            entry["score"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda c: -c["score"])


def doc_names(question: str, cfg: dict, explicit: dict | None) -> list[str] | None:
    """Filings to search: the router's explicit filters if given, else the question's (row 4 on), else all."""
    if explicit:
        if explicit.get("doc_names"):
            return list(explicit["doc_names"])
        return qfilters.docs_for(explicit.get("company"), explicit.get("years") or (), explicit.get("quarter"))
    return qfilters.filter_docs(question) if cfg.get("metadata_filter") else None


def build_filter(docs: list[str] | None, exclude: list[str] | None) -> models.Filter | None:
    must = [models.FieldCondition(key="doc_name", match=models.MatchAny(any=docs))] if docs else []
    must_not = [models.HasIdCondition(has_id=[point_id(c) for c in exclude])] if exclude else []
    return models.Filter(must=must, must_not=must_not) if must or must_not else None


def retrieve_many(queries: list[str], cfg: dict | None = None, *, filters: dict | None = None,
                  exclude: list[str] | None = None) -> list[dict]:
    """One search per sub-query; results interleaved (best of each first), duplicates dropped.
    Up to ``top_k`` per sub-query, so every part of a multi-part question keeps its evidence."""
    lists = [retrieve(q, cfg, filters=filters, exclude=exclude) for q in queries]
    out, seen = [], set()
    for rank in zip_longest(*lists):
        for c in rank:
            if c and c["chunk_id"] not in seen:
                seen.add(c["chunk_id"])
                out.append(c)
    return out


def retrieve(question: str, cfg: dict | None = None, *, filters: dict | None = None,
             exclude: list[str] | None = None) -> list[dict]:
    cfg = cfg or {}
    use_dense, use_bm25 = cfg.get("dense", True), cfg.get("bm25", False)
    if not (use_dense or use_bm25):
        raise ValueError("retrieval needs dense or bm25 (or both)")

    top_k = cfg.get("top_k", 5)
    use_rerank = cfg.get("reranker", False)
    several = use_rerank or (use_dense and use_bm25)
    limit = cfg.get("candidates", 50) if several else top_k
    collection = collection_name(cfg.get("chunking", "fixed_800_100") + ("_prefix" if cfg.get("contextual_prefix") else ""))
    flt = build_filter(doc_names(question, cfg, filters), exclude)

    lists = []
    if use_dense:
        lists.append(_search(collection, DENSE, list(_query_vector(question)), limit, flt))
    if use_bm25:
        lists.append(_search(collection, BM25, bm25.query_vector(question), limit, flt))
    hits = lists[0] if len(lists) == 1 else rrf(lists)

    if use_rerank:
        return rerank.rerank(question, hits[: cfg.get("rerank_candidates", 30)], top_k)
    return hits[:top_k]
