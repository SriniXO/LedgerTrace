"""retrieve(): question -> top chunks (A2.4: dense only).

The interface agreed in docs/TODO.md:  ``retrieve(question: str, cfg: dict) -> list[Chunk]``.

``cfg`` is either an eval config (retrieval keys under ``retrieval:``) or just that section:

    retrieval:
      chunking: fixed_800_100 # which chunk file / Qdrant collection (chunks_{chunking})
      top_k: 5
      dense: true
      bm25: false             # A3.1-A3.2
      reranker: false         # A3.3
      metadata_filter: false  # A3.4
      contextual_prefix: false  # A4.3

Each returned chunk is the stored chunk record (doc_name, company, period, filing_type, section,
page, chunk_type, text, access_groups, ...) plus ``score`` (cosine similarity) and ``rank`` (1 = best).
Options that are not built yet raise instead of being silently ignored, so an ablation row can
never report numbers for a component it did not run.
"""

from qdrant_client import QdrantClient

from app.retrieval.embed import embed_queries, embed_query
from app.retrieval.index import DENSE, collection_name, get_client

DEFAULTS = {"chunking": "fixed_800_100", "top_k": 5, "dense": True,
            "bm25": False, "reranker": False, "metadata_filter": False, "contextual_prefix": False}
NOT_BUILT = ["bm25", "reranker", "metadata_filter", "contextual_prefix"]


def retrieval_config(cfg: dict | None) -> dict:
    """Defaults overlaid with ``cfg['retrieval']`` (or ``cfg`` itself if it is the section)."""
    cfg = cfg or {}
    section = cfg.get("retrieval", cfg)
    unknown = set(section) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown retrieval option(s): {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    out = DEFAULTS | section
    for key in NOT_BUILT:
        if out[key]:
            raise NotImplementedError(f"retrieval.{key} is not built yet (see docs/TODO.md, A3)")
    if not out["dense"]:
        raise ValueError("retrieval.dense is the only search built so far; it cannot be off")
    if int(out["top_k"]) < 1:
        raise ValueError("retrieval.top_k must be at least 1")
    return out


def retrieve(question: str, cfg: dict | None = None, client: QdrantClient | None = None,
             query_vector=None) -> list[dict]:
    """Top ``top_k`` chunks for one question, best first."""
    rc = retrieval_config(cfg)
    vec = query_vector if query_vector is not None else embed_query(question)
    return _search(client or get_client(), rc, vec)


def retrieve_batch(questions: list[str], cfg: dict | None = None, client: QdrantClient | None = None,
                   query_cache=None) -> list[list[dict]]:
    """``retrieve`` for many questions; question vectors are embedded together and cached on disk."""
    rc = retrieval_config(cfg)
    vecs = embed_queries(questions, query_cache)
    client = client or get_client()
    return [_search(client, rc, v) for v in vecs]


def _search(client: QdrantClient, rc: dict, vec) -> list[dict]:
    points = client.query_points(
        collection_name(rc["chunking"]),
        query=[float(x) for x in vec],
        using=DENSE,
        limit=int(rc["top_k"]),
        with_payload=True,
    ).points
    return [p.payload | {"score": p.score, "rank": i} for i, p in enumerate(points, 1)]
