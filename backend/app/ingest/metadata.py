"""Filing metadata: company, fiscal year/quarter, filing type, sector.

Prefer the upstream document-information file; parse the doc name only as a fallback
(and always for the quarter, which upstream stores only in the name).

Doc names look like ``{COMPANY}_{PERIOD}_{TYPE}[_dated-YYYY-MM-DD]``:
  3M_2018_10K, JOHNSON_JOHNSON_2016_10K, BESTBUY_2024Q2_10Q,
  AMCOR_2022_8K_dated-2022-04-26, ADOBE_2022_8K_dated_2023-02-21, PG_2023_annualreport,
  MCDONALDS_8K_dated-2023-01-06 (no period), PG_E_2023_EARNINGS-dated-2023-06-01
Never "fix" upstream misspellings (e.g. ACTIVSIONBLIZZARD): names are join keys.
"""

import re
from dataclasses import asdict, dataclass

DOC_NAME_RE = re.compile(
    r"^(?P<company>.+?)(?:_(?P<year>\d{4})(?:Q(?P<quarter>[1-4]))?)?"
    r"_(?P<type>10K|10Q|8K|EARNINGS|ANNUALREPORT)"
    r"(?:[-_]dated[-_](?P<date>\d{4}-\d{2}-\d{2}))?$",
    re.IGNORECASE,
)

# Upstream doc_type values -> our normalized filing_type
DOC_TYPE_MAP = {
    "10k": "10-K",
    "10q": "10-Q",
    "8k": "8-K",
    "earnings": "EARNINGS",
    "10k_annualreport": "ANNUAL_REPORT",
}
NAME_TYPE_MAP = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K", "EARNINGS": "EARNINGS", "ANNUALREPORT": "ANNUAL_REPORT"}


@dataclass(frozen=True)
class FilingMeta:
    doc_name: str
    company: str
    year: int
    quarter: int | None
    filing_type: str
    filing_date: str | None
    sector: str | None

    @property
    def period(self) -> str:
        return f"{self.year}Q{self.quarter}" if self.quarter else f"FY{self.year}"

    def to_dict(self) -> dict:
        return asdict(self) | {"period": self.period}


def parse_doc_name(doc_name: str) -> dict:
    m = DOC_NAME_RE.match(doc_name)
    if not m or not (m["year"] or m["date"]):
        raise ValueError(f"Unrecognized doc name: {doc_name!r}")
    return {
        "company": m["company"],
        "year": int(m["year"] or m["date"][:4]),
        "quarter": int(m["quarter"]) if m["quarter"] else None,
        "filing_type": NAME_TYPE_MAP[m["type"].upper()],
        "filing_date": m["date"],
    }


def build_meta(doc_name: str, doc_info: dict | None = None) -> FilingMeta:
    parsed = parse_doc_name(doc_name)
    info = doc_info or {}
    return FilingMeta(
        doc_name=doc_name,
        company=info.get("company") or parsed["company"],
        year=int(info["doc_period"]) if info.get("doc_period") else parsed["year"],
        quarter=parsed["quarter"],
        filing_type=DOC_TYPE_MAP.get(str(info.get("doc_type", "")).lower(), parsed["filing_type"]),
        filing_date=parsed["filing_date"],
        sector=info.get("gics_sector"),
    )
