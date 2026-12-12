"""Retrieval: embeddings, Qdrant index, search. ``retrieve`` is the agreed entry point (A2.4)."""

from app.retrieval.search import retrieve, retrieve_batch

__all__ = ["retrieve", "retrieve_batch"]
