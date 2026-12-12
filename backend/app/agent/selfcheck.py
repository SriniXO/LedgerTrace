"""Numeric self-check (B5.4): every number in the answer must come from the evidence.

A number in the answer is supported if it matches (after rounding to the precision it is written
with, or within 0.5%) a number in a retrieved chunk, a calculator result or the question, at the
same scale or a thousand/million/billion apart ("$1.6 billion" vs "1,577" million) or as percent
vs ratio. Ignored: citation markers [n], years 1990-2039 written as 4 plain digits and whole numbers below 13 (counts,
"Q2", "Item 7").
"""

import re

from app.llm.answer import CITATION

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_SCALES = (1, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9, 100, 0.01)
REL_TOLERANCE = 0.005


def numbers(text: str) -> list[tuple[float, int, str]]:
    """(value, decimals written, as written) of each unsigned number in ``text``."""
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group().rstrip(",").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        out.append((value, len(raw.split(".")[1]) if "." in raw else 0, m.group().rstrip(",")))
    return out


def _ignored(value: float, decimals: int, raw: str) -> bool:
    year = raw.isdigit() and len(raw) == 4 and 1990 <= value <= 2039  # "2018", but not "1,999"
    return decimals == 0 and (value < 13 or year)


def _supported(value: float, decimals: int, evidence: list[float]) -> bool:
    half_step = 0.5 * 10 ** -decimals  # "24.3" stands for anything in [24.25, 24.35]
    for e in evidence:
        for s in _SCALES:
            target = e / s
            diff = abs(value - target)
            if diff <= half_step + 1e-9 or diff <= REL_TOLERANCE * target:
                return True
    return False


def unsupported_numbers(answer: str, sources: list[str], extra: list[float] = ()) -> list[str]:
    """Numbers in ``answer`` found in none of ``sources`` or ``extra`` (calculator results), as written."""
    evidence = [v for text in sources for v, _, _ in numbers(text)] + [abs(x) for x in extra]
    return [raw for value, decimals, raw in numbers(CITATION.sub(" ", answer))
            if not _ignored(value, decimals, raw) and not _supported(value, decimals, evidence)]
