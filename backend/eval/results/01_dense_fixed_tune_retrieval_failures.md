# Retrieval failures: `01_dense_fixed` on `tune` (50 questions)

Recall@5 **0.380**, MRR **0.288**. At least one evidence page in the top 5: **22/50**.

| Outcome | Questions | Meaning |
|---|---|---|
| hit | 16 | every evidence page in the top 5 |
| partial | 6 | some evidence pages in the top 5 |
| wrong page | 24 | right filing, wrong pages |
| wrong filing | 3 | right company, other filings only (e.g. wrong year / form) |
| wrong company | 1 | no chunk from the right company |

| Question type | hit | partial | wrong page | wrong filing | wrong company |
|---|---|---|---|---|---|
| domain-relevant | 4 | 2 | 8 | 2 | 1 |
| metrics-generated | 5 | 4 | 8 | 0 | 0 |
| novel-generated | 7 | 0 | 8 | 1 | 0 |

## Examples

### financebench_id_00723: wrong company
- Question: Does AMEX have an improving operating margin profile as of 2022? If operating margin is not a useful metric for a company like this, then state that and explain why.
- Evidence: AMERICANEXPRESS_2022_10K p95
- Retrieved (top 5): 3M_2022_10K p20, AES_2022_10K p101, BESTBUY_2024Q2_10Q p19, COCACOLA_2021_10K p46, 3M_2018_10K p29

### financebench_id_00283: wrong filing
- Question: How much does Pfizer expect to pay to spin off Upjohn in the future in USD million?
- Evidence: Pfizer_2023Q2_10Q p40
- Retrieved (top 5): PFIZER_2021_10K p70, PFIZER_2021_10K p75, PFIZER_2021_10K p70, PFIZER_2021_10K p31, PFIZER_2021_10K p62

### financebench_id_00499: wrong page
- Question: Is 3M a capital-intensive business based on FY2022 data?
- Evidence: 3M_2022_10K p47, 3M_2022_10K p49, 3M_2022_10K p51
- Retrieved (top 5): 3M_2022_10K p38, 3M_2022_10K p33, 3M_2022_10K p63, 3M_2022_10K p37, 3M_2022_10K p39

### financebench_id_00711: wrong filing
- Question: Roughly how many times has JnJ sold its inventory in FY2022? Calculate inventory turnover ratio for FY2022; if conventional inventory management is not meaningful for the company then state that and explain why.
- Evidence: JOHNSON_JOHNSON_2022_10K p45, JOHNSON_JOHNSON_2022_10K p46
- Retrieved (top 5): JPMORGAN_2022Q2_10Q p177, JPMORGAN_2022_10K p290, JPMORGAN_2023Q2_10Q p44, JOHNSON_JOHNSON_2022Q4_EARNINGS p0, JPMORGAN_2022_10K p291

### financebench_id_00521: wrong page
- Question: What are major acquisitions that Ulta Beauty has done in FY2023 and FY2022?
- Evidence: ULTABEAUTY_2023_10K p56
- Retrieved (top 5): ULTABEAUTY_2023Q4_EARNINGS p0, ULTABEAUTY_2023_10K p9, ULTABEAUTY_2023Q4_EARNINGS p3, ULTABEAUTY_2023_10K p8, ULTABEAUTY_2023_10K p7
