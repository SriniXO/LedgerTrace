"""Query rewrite for the agent's self-check retry (A5.2).

When the self-check finds a number in the answer that is not in the retrieved chunks, the agent
retrieves once more with a rewritten query:

    retrieve_retry(question, cfg, seen=[chunk_id, ...], filters=None) -> list[chunk]

1. The LLM turns the question into a short search query: company, period, the statement and line
   items that hold the answer; format and rounding instructions dropped (they match boilerplate).
2. The search keeps the original question's filings (the rewrite may drop the company or year),
   or the router's explicit ``filters``, and skips the chunks already tried (``seen``).
LLM calls go through app.llm (cached, so a rerun costs no tokens). If the rewrite fails or comes
back empty, the original question is used.
"""

from app.llm.client import complete
from app.retrieval import filters as qfilters
from app.retrieval.search import retrieve

SYSTEM = "You turn questions about SEC filings into short search queries. Reply with the query only."
PROMPT = """Rewrite the question as one search query for the filing page that holds the answer.
Keep the company name and fiscal period. Name the financial statement and line items that hold the data
(for example: consolidated statement of cash flows purchases of property plant and equipment).
Drop instructions about units, rounding or answer format. One line, no quotes.

Question: {question}"""
MAX_QUERY_CHARS = 300


def rewrite_query(question: str, model: str | None = None) -> str:
    try:
        text = complete(PROMPT.format(question=question), system=SYSTEM, model=model, max_tokens=1024).text
    except Exception:  # noqa: BLE001 - a failed rewrite must not stop the retry
        return question
    line = next((ln.strip().strip("\"'") for ln in text.splitlines() if ln.strip()), "")
    return line[:MAX_QUERY_CHARS] or question


def retrieve_retry(question: str, cfg: dict | None = None, *, seen: list[str] | None = None,
                   filters: dict | None = None, model: str | None = None) -> list[dict]:
    cfg = cfg or {}
    if not filters and cfg.get("metadata_filter"):
        docs = qfilters.filter_docs(question)  # from the original question, not the rewrite
        filters = {"doc_names": docs} if docs else None
    return retrieve(rewrite_query(question, model), cfg, filters=filters, exclude=seen)
