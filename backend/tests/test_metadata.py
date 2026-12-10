import pytest

from app.config import DOCUMENTS_FILE
from app.ingest.metadata import build_meta, parse_doc_name


@pytest.mark.parametrize(
    "name, expected",
    [
        ("3M_2018_10K", {"company": "3M", "year": 2018, "quarter": None, "filing_type": "10-K", "filing_date": None}),
        ("JOHNSON_JOHNSON_2016_10K", {"company": "JOHNSON_JOHNSON", "year": 2016, "filing_type": "10-K"}),
        ("BESTBUY_2024Q2_10Q", {"company": "BESTBUY", "year": 2024, "quarter": 2, "filing_type": "10-Q"}),
        ("AMCOR_2023Q4_EARNINGS", {"quarter": 4, "filing_type": "EARNINGS"}),
        ("AMCOR_2022_8K_dated-2022-04-26", {"filing_type": "8-K", "filing_date": "2022-04-26"}),
        ("ADOBE_2022_8K_dated_2023-02-21", {"filing_type": "8-K", "filing_date": "2023-02-21"}),
        ("PG_2023_annualreport", {"company": "PG", "filing_type": "ANNUAL_REPORT"}),
        ("ACTIVSIONBLIZZARD_2023Q2_10Q", {"company": "ACTIVSIONBLIZZARD"}),  # upstream typo kept
        ("MCDONALDS_8K_dated-2023-01-06", {"company": "MCDONALDS", "year": 2023, "filing_type": "8-K"}),
        ("PG_E_2023_EARNINGS-dated-2023-06-01", {"company": "PG_E", "year": 2023, "filing_date": "2023-06-01"}),
    ],
)
def test_parse_doc_name(name, expected):
    parsed = parse_doc_name(name)
    for key, value in expected.items():
        assert parsed[key] == value


def test_parse_doc_name_rejects_garbage():
    with pytest.raises(ValueError):
        parse_doc_name("not_a_filing")


def test_build_meta_prefers_upstream_info():
    info = {"company": "Best Buy", "doc_type": "10q", "doc_period": 2024, "gics_sector": "Consumer Discretionary"}
    meta = build_meta("BESTBUY_2024Q2_10Q", info)
    assert meta.company == "Best Buy"
    assert meta.filing_type == "10-Q"
    assert meta.period == "2024Q2"
    assert meta.sector == "Consumer Discretionary"


@pytest.mark.data
@pytest.mark.skipif(not DOCUMENTS_FILE.exists(), reason="run scripts.download_data first")
def test_every_upstream_doc_name_parses():
    from app.dataset import load_documents

    for name, info in load_documents().items():
        build_meta(name, info)
