"""Router (B5.1) and multi-part splitting (B5.2).

    route(question) -> Route(kind, parts, usage)

kind: "numeric" (needs figures, maybe arithmetic), "narrative" (explanation, yes/no, lists) or
"multi-part" (asks several things that need different evidence; ``parts`` holds 2-3 standalone
sub-questions, each naming the company and period). One short LLM call, cached; if it fails or its
reply cannot be parsed, keyword rules decide and the question is not split.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.llm.client import complete

KINDS = ("numeric", "narrative", "multi-part")
MAX_PARTS = 3

SYSTEM = "You classify questions about SEC filings. Reply with JSON only."
PROMPT = """Classify the question.
- "numeric": the answer is a figure or needs arithmetic on figures (amounts, ratios, margins, growth).
- "narrative": the answer is an explanation, a yes/no judgement, a list or a description.
- "multi-part": it asks two or more separate things that need different parts of the filing.
For "multi-part", also give each part as a standalone question that names the company and period.

Reply as JSON: {{"kind": "numeric" | "narrative" | "multi-part", "parts": ["...", "..."]}}
("parts" only for multi-part).

Question: {question}"""

_NUMERIC_HINTS = re.compile(
    r"\b(how much|how many|calculate|ratio|margin|percent|%|usd|amount|average|growth|change in|"
    r"turnover|days|eps|ebitda|capex|revenue|income|cash flow|total)\b", re.IGNORECASE)
_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class Route:
    kind: str
    parts: list[str] = field(default_factory=list)  # sub-questions; empty unless multi-part
    usage: dict = field(default_factory=dict)  # input_tokens / output_tokens / cached of the router call


def rule_kind(question: str) -> str:
    return "numeric" if _NUMERIC_HINTS.search(question) else "narrative"


def parse(text: str) -> tuple[str, list[str]] | None:
    m = _JSON.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    kind = data.get("kind")
    if kind not in KINDS:
        return None
    parts = [p.strip() for p in data.get("parts") or [] if isinstance(p, str) and p.strip()][:MAX_PARTS]
    if kind == "multi-part" and len(parts) < 2:
        return None  # a "multi-part" with one part is just a question: let the rules decide
    return kind, (parts if kind == "multi-part" else [])


def route(question: str, model: str | None = None) -> Route:
    try:
        r = complete(PROMPT.format(question=question), system=SYSTEM, model=model, max_tokens=1024)
    except Exception:  # noqa: BLE001 - routing must never stop the agent
        return Route(rule_kind(question))
    usage = {"input_tokens": r.input_tokens or 0, "output_tokens": r.output_tokens or 0, "cached": r.cached}
    parsed = parse(r.text)
    if parsed is None:
        return Route(rule_kind(question), usage=usage)
    return Route(parsed[0], parsed[1], usage)
