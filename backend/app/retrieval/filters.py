"""Metadata filters from the question text (A3.4): company + fiscal period -> which filings to search.

    filter_docs(question) -> list[doc_name] | None      # None = no company found, search everything

- Company: the corpus's company names plus common short forms (JnJ, AMEX, JPM, ...).
- Period: the latest fiscal year mentioned (FY2022, FY22, 2019, "May 26, 2023"), because a filing
  also reports the years before it. If the company has no filing for that year, the nearest later
  year is used (a FY2021 10-K holds FY2019 figures). A quarter (Q2, "first quarter", H1 -> Q2)
  narrows further, but only if such a filing exists.
Nothing here is the question's gold label: only the question text and the document list are used.
"""

import re
from functools import lru_cache

from app.config import PROCESSED_DIR
from app.dataset import read_jsonl

ALIASES = {
    "3M": ["3m"],
    "AES Corporation": ["aes"],
    "AMD": ["amd", "advanced micro devices"],
    "Activision Blizzard": ["activision", "activision blizzard"],
    "Adobe": ["adobe"],
    "Amazon": ["amazon"],
    "Amcor": ["amcor"],
    "American Express": ["american express", "amex"],
    "American Water Works": ["american water"],
    "Best Buy": ["best buy", "bestbuy"],
    "Boeing": ["boeing"],
    "CVS Health": ["cvs"],
    "Coca-Cola": ["coca-cola", "coca cola", "coke"],
    "Corning": ["corning"],
    "Costco": ["costco"],
    "Foot Locker": ["foot locker", "footlocker"],
    "General Mills": ["general mills"],
    "JPMorgan": ["jpmorgan", "jp morgan", "jpm"],
    "Johnson & Johnson": ["johnson & johnson", "johnson and johnson", "jnj", "j&j"],
    "Kraft Heinz": ["kraft heinz", "kraft"],
    "Lockheed Martin": ["lockheed"],
    "MGM Resorts": ["mgm"],
    "Microsoft": ["microsoft", "msft"],
    "Netflix": ["netflix"],
    "Nike": ["nike"],
    "Paypal": ["paypal"],
    "PepsiCo": ["pepsico", "pepsi"],
    "Pfizer": ["pfizer"],
    "Ulta Beauty": ["ulta"],
    "Verizon": ["verizon"],
    "Walmart": ["walmart", "wal-mart"],
}
_CASE_SENSITIVE = {"Block": re.compile(r"\bBlock\b")}  # "block" is also an ordinary word

_FY4 = re.compile(r"\bfy\s?((?:19|20)\d{2})")
_FY2 = re.compile(r"\bfy\s?(\d{2})\b")
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_QUARTER = re.compile(r"\bq([1-4])\b|fy\s?\d{2,4}\s?q([1-4])\b")
_QUARTER_WORDS = {"first quarter": 1, "second quarter": 2, "third quarter": 3, "fourth quarter": 4,
                  "h1": 2, "first half": 2}


def _alias_pattern(alias: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])")


_PATTERNS = {company: [_alias_pattern(a) for a in aliases] for company, aliases in ALIASES.items()}


@lru_cache(maxsize=1)
def _documents() -> list[dict]:
    return read_jsonl(PROCESSED_DIR / "documents.jsonl")


def companies(question: str) -> list[str]:
    q = question.lower()
    found = [c for c, pats in _PATTERNS.items() if any(p.search(q) for p in pats)]
    return found + [c for c, pat in _CASE_SENSITIVE.items() if pat.search(question)]


def years(question: str) -> list[int]:
    q = question.lower()
    found = {int(y) for y in _FY4.findall(q) + _YEAR.findall(q)}
    found |= {2000 + int(y) for y in _FY2.findall(q)}
    return sorted(found)


def quarter(question: str) -> int | None:
    q = question.lower()
    m = _QUARTER.search(q)
    if m:
        return int(m.group(1) or m.group(2))
    return next((n for words, n in _QUARTER_WORDS.items() if _alias_pattern(words).search(q)), None)


def filter_docs(question: str) -> list[str] | None:
    return docs_for(companies(question), years(question), quarter(question))


def docs_for(company_names, year_list=(), qtr: int | None = None) -> list[str] | None:
    """Filings of these companies for the latest of ``year_list`` (or the nearest later year), narrowed
    to quarter ``qtr`` if such a filing exists. None when no company is given. Also used for the
    explicit filters from the agent's router (A5.1)."""
    names = {company_names} if isinstance(company_names, str) else set(company_names or ())
    if not names:
        return None
    docs = [d for d in _documents() if d["company"] in names]
    if year_list:
        target = max(year_list)
        later = sorted({d["year"] for d in docs if d["year"] >= target})
        if later:
            docs = [d for d in docs if d["year"] == later[0]]
    if qtr and any(d["quarter"] == qtr for d in docs):
        docs = [d for d in docs if d["quarter"] == qtr]
    return sorted(d["doc_name"] for d in docs) or None
