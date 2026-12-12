"""BM25 as Qdrant sparse vectors (A3.1).

Each chunk gets a sparse vector ``bm25`` whose weight per term is BM25's term-frequency part:

    tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

The collection's sparse vector uses ``modifier=IDF``, so Qdrant multiplies in each term's IDF from
the whole collection at query time. A query vector is weight 1 per distinct query term, so the
dot product Qdrant computes is exactly the BM25 score. Metadata filters apply to it like to dense.

Tokens: lower-case letters/digits, a small stop-word list removed, no stemming; "FY2018" -> "2018"
(questions say FY2018, filings mostly just 2018). A term's index is
a stable hash of the term (crc32), so no vocabulary file is needed.
"""

import re
import zlib
from collections import Counter

from qdrant_client import models

K1, B = 1.2, 0.75
_TOKEN = re.compile(r"[a-z0-9]+")
_FISCAL_YEAR = re.compile(r"^fy((?:19|20)\d{2})$")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were what which "
    "with how much did does do their they our we you your than then there these those".split()
)


def tokenize(text: str) -> list[str]:
    tokens = (_FISCAL_YEAR.sub(r"\1", t) for t in _TOKEN.findall(text.lower()))
    return [t for t in tokens if t not in STOPWORDS]


def term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8"))


def avg_length(texts: list[str]) -> float:
    return sum(len(tokenize(t)) for t in texts) / max(len(texts), 1)


def doc_vector(text: str, avg_len: float) -> models.SparseVector:
    tokens = tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / avg_len) if avg_len else K1
    tf = Counter(term_id(t) for t in tokens)
    ids = sorted(tf)
    return models.SparseVector(indices=ids, values=[tf[i] * (K1 + 1) / (tf[i] + norm) for i in ids])


def query_vector(text: str) -> models.SparseVector:
    ids = sorted({term_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))
