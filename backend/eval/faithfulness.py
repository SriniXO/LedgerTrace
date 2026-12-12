"""Faithfulness (B5.6), as RAGAS defines it: the share of the answer's claims that the sources support.

    faithfulness(answer, chunks) -> (score 0..1 or None, usage)

RAGAS does this in two LLM calls per answer (split into claims, then verify each) and pulls in ~23
packages, including the retired langchain-community. Here one call does both: the LLM lists the
answer's claims and marks each supported or not by the numbered sources; score = supported / claims.
Abstentions and answers with no claims get None (not scored). Cached like every LLM call.
"""

from __future__ import annotations

import json
import re

from app.llm.answer import build_prompt
from app.llm.client import complete

SYSTEM = "You check whether an answer is supported by its sources. Reply with JSON only."
PROMPT = """{sources}

Answer to check:
{answer}

Split the answer into its separate factual claims (each figure or statement is one claim; ignore
citation markers like [1]). For each claim decide if the sources above state it or it follows from
them by simple arithmetic. Reply as JSON:
{{"claims": [{{"claim": "...", "supported": true}}, ...]}}"""
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def faithfulness(question: str, answer: str, chunks: list[dict], *, model: str | None = None) -> tuple[float | None, dict]:
    sources = build_prompt(question, chunks).rsplit("\n\nQuestion:", 1)[0]
    r = complete(PROMPT.format(sources=sources, answer=answer), system=SYSTEM, model=model, max_tokens=2048)
    usage = {"input_tokens": r.input_tokens or 0, "output_tokens": r.output_tokens or 0}
    m = _JSON.search(r.text)
    try:
        claims = json.loads(m.group())["claims"] if m else []
    except (json.JSONDecodeError, KeyError, TypeError):
        claims = []
    flags = [bool(c.get("supported")) for c in claims if isinstance(c, dict)]
    return (sum(flags) / len(flags) if flags else None), usage
