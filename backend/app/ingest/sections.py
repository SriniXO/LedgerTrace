"""Section headings in filings (A4.2): "Item 7. Management's Discussion ...", "ITEM 1A. RISK FACTORS",
"Item 2.02 Results of Operations" (8-K).

A heading is a short line that starts with "Item <number>" followed by nothing or a capitalised
title ("Item 8 of this report" in running text is not one). A page with 3 or more different
headings is a table of contents and changes nothing. Earnings releases have no items, so their
chunks keep section None.
"""

import re

_HEADING = re.compile(r"^item\s+(\d{1,2}(?:\.\d{2})?[a-c]?)\b\.?\s*[:\-–—]?\s*(.*)$", re.IGNORECASE)
MAX_HEADING_CHARS = 150
MAX_TITLE_CHARS = 80
TOC_MIN_HEADINGS = 3

# Standard 10-K titles, used when the heading line has no title of its own
TEN_K_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity", "6": "Selected Financial Data",
    "7": "Management's Discussion and Analysis", "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data", "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation", "12": "Security Ownership", "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services", "15": "Exhibits and Financial Statement Schedules",
}


def heading(line: str, filing_type: str | None = None) -> str | None:
    """Section label for a heading line ("Item 8. Financial Statements and Supplementary Data"), else None."""
    line = " ".join(line.split())
    if len(line) > MAX_HEADING_CHARS:
        return None
    m = _HEADING.match(line)
    if not m:
        return None
    number = m.group(1).upper()
    title = m.group(2).strip(" .")
    if title and not title[0].isupper():
        return None  # "Item 8 of this report ...": a reference in running text, not a heading
    if not title:
        title = TEN_K_TITLES.get(number, "") if filing_type == "10-K" else ""
    title = title[:MAX_TITLE_CHARS].rstrip()
    return f"Item {number}. {title}" if title else f"Item {number}"


def split_sections(text: str, current: str | None, filing_type: str | None = None) -> tuple[list[tuple[str | None, str]], str | None]:
    """Split ``text`` at heading lines. Returns ([(section, piece), ...], section at the end).

    The piece before the first heading keeps ``current`` (the section carried over from earlier pages).
    """
    lines = text.splitlines(keepends=True)
    found = [(i, h) for i, ln in enumerate(lines) if (h := heading(ln, filing_type))]
    if not found or len({h.split(".")[0] for _, h in found}) >= TOC_MIN_HEADINGS:
        return [(current, text)], current
    pieces, start, section = [], 0, current
    for i, h in found:
        if i > start:
            pieces.append((section, "".join(lines[start:i])))
        section, start = h, i
    pieces.append((section, "".join(lines[start:])))
    return [(s, p) for s, p in pieces if p.strip()], section
