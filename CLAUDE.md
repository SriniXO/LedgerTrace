# CLAUDE.md

Guidance for Claude Code (and human contributors) working in this repository.

## Project: LedgerTrace

LedgerTrace (working name in the original proposal: *FilingLens*) is a retrieval-augmented generation (RAG)
system that answers natural-language questions over SEC filings (10-K, 10-Q, 8-K, earnings releases)
with **page-level citations** and **measured accuracy**. It uses only pre-trained models: no fine-tuning.

### Who uses it

- **Financial analysts** at banks and investment firms
- **Equity research teams**
- Secondary: anyone who needs to verify a figure or disclosure in a long regulatory filing
  (credit analysts, auditors, finance students)

### Why they use it

- Finding one figure in a 300-page filing by hand takes 10 to 20 minutes.
- General-purpose chatbots answer fast but often give wrong numbers, figures from the wrong fiscal year,
  or claims with no source.
- LedgerTrace answers in seconds, cites the exact page for every claim, does arithmetic in Python rather
  than in the LLM, checks that every number in the answer appears in the evidence, and **abstains instead
  of guessing**. Its accuracy is reported against a public benchmark, so users know how far to trust it.

### What makes it different from a basic PDF chatbot

1. Structure-aware chunking that keeps financial tables whole, with headers on every table chunk
2. Hybrid retrieval: BM25 + dense embeddings fused with Reciprocal Rank Fusion (RRF), then a cross-encoder reranker
3. Metadata filters on company, fiscal period and section, so near-identical filings from different years are not confused
4. LangGraph agent: query router, multi-part question splitting, a Python calculation tool, a numeric self-check, abstention
5. Quantitative evaluation on FinanceBench with an ablation study for every component

## Goal and scope (v1, 6 weeks)

**In scope:** filings covered by the FinanceBench open-source questions; hybrid search + reranker;
table-aware section chunking with company/year/section tags; LangGraph agent (routing, Python calculations,
numeric self-check, abstention); FastAPI service in Docker Compose; an evaluation script that runs every
pipeline version.

**Out of scope (v1):** access control, XBRL routing (stretch goal), a polished UI (Swagger docs are enough).

**Assumptions:** 12 to 15 hours a week, paid LLM API access, a laptop with no GPU.

## Dataset: FinanceBench

- Source: https://github.com/patronus-ai/financebench
- Paper: Islam, Kannappan, Kiela, Qian, Scherrer, Vidgen. *FinanceBench: A New Benchmark for Financial
  Question Answering*. 2023. arXiv:2311.11944
- Full benchmark: 10,231 questions about publicly traded companies. **We use the open-source sample: 150 questions.**
- The upstream README does not state a license; check before redistributing PDFs. PDFs are **git-ignored** here.

### Files (upstream `data/` and `pdfs/`)

| File | Contents |
|---|---|
| `data/financebench_open_source.jsonl` | The 150 questions, answers and evidence |
| `data/financebench_document_information.jsonl` | One row per filing: metadata and source link |
| `pdfs/{doc_name}.pdf` | Source filings |

### Question fields (`financebench_open_source.jsonl`)

| Field | Type | Notes |
|---|---|---|
| `financebench_id` | int | Question id |
| `question` | str | |
| `answer` | str | Gold answer |
| `justification` | str | Why the answer is correct |
| `question_type` | str | `metrics-generated`, `domain-relevant`, `novel-generated` |
| `question_reasoning` | str | Reasoning type needed |
| `domain_question_num` | str | `dg01` to `dg25`, or `None` |
| `dataset_subset_label` | str | `OPEN_SOURCE` |
| `company` | str | |
| `doc_name` | str | Joins to the document file and the PDF name |
| `evidence` | list | Items with `evidence_text`, `evidence_doc_name`, `evidence_page_num`, `evidence_text_full_page` |

**`evidence_page_num` is zero-indexed.** Add 1 for display; compare against PyMuPDF page indices (also zero-based) without adjusting.

### Document fields (`financebench_document_information.jsonl`)

`doc_name`, `company`, `doc_type` (`10K`, `10Q`, `8K`, `EARNINGS`, `10K_ANNUAL`), `doc_period` (int),
`doc_link`, and a GICS sector field spelled `comany_sector_gics` upstream (sic).

### Doc-name pattern

`{COMPANY}_{PERIOD}_{TYPE}`, e.g. `3M_2015_10K`, `BESTBUY_2024Q2_10Q`, `AMCOR_2023Q4_EARNINGS`.
Exceptions to handle in the parser:
- Some 8-Ks carry a date suffix: `AMCOR_2022_8K_dated-2022-04-26` (and some without the `dated-` prefix).
- Upstream misspellings exist (e.g. `ACTIVSIONBLIZZARD`); never "fix" names, since they are join keys.
Prefer `financebench_document_information.jsonl` for metadata and use the name pattern only as a fallback.

### Splits

- **50 questions for tuning**, **100 held out** for final scores only. Use a fixed random seed and commit the
  split files under `data/splits/`.
- Never tune prompts, thresholds or configs on the held-out 100, or the reported numbers are inflated.

## Planned stack

| Part | Choice | Local alternative |
|---|---|---|
| PDF parsing | PyMuPDF; Docling for tables | same |
| Vector store | Qdrant (dense + sparse) | same |
| Embeddings | Hugging Face `BAAI/bge-m3` via sentence-transformers, run locally on CPU (decided: no OpenAI embeddings) | `BAAI/bge-small-en-v1.5` for fast debugging only |
| Reranker | Cohere Rerank | BAAI bge-reranker-v2-m3 |
| LLM | GPT-4o-mini or Claude Haiku class | Llama 3.1 8B via Ollama |
| Orchestration | LangGraph | same |
| Serving | FastAPI + Docker Compose | same |

### Embedding notes

- Size chunks with the embedding model's own tokenizer (`AutoTokenizer` for `BAAI/bge-m3`), not tiktoken.
  tiktoken is still used to count LLM tokens for cost.
- bge-m3 accepts up to 8,192 tokens, so 800-token chunks fit. bge-small/base-en-v1.5 truncate at **512 tokens**:
  if one of those is used, chunks must be at most ~500 tokens or their tail is silently dropped.
- Normalize embeddings and use cosine distance in Qdrant (bge-m3 dense vectors are 1,024-dim).
- Embedding the corpus on CPU takes a long time: embed once, cache to disk, and never re-embed unchanged chunks.
- Queries and passages use the same model; bge-m3 needs no query instruction prefix.

## Repository layout (target)

```
data/            FinanceBench questions and splits (PDFs git-ignored)
src/
  ingest/        PDF parsing, chunking, metadata, contextual prefixes
  retrieval/     dense, BM25, RRF fusion, reranker, metadata filters
  agent/         LangGraph graph: router, tools, self-check
  api/           FastAPI app (/ask)
eval/
  run_eval.py    runs one pipeline config on a split
  configs/       one YAML per ablation row
  results/       scores and failure logs per run
docker-compose.yml   API + Qdrant
```

Keep ingestion, retrieval, agent and evaluation in separate modules: **each ablation row must be a config
change, not a code rewrite.**

### Chunk schema (every chunk)

`doc_name`, `company`, `period`, `filing_type`, `section`, `page`, `chunk_type` (`text` | `table`),
`access_groups: ["public"]`. The last field is unused in v1 but lets v2 add access control without re-indexing.

Contextual prefix example: `[3M | 10-K | FY2018 | Item 8 | Cash flow statement]`.

## Evaluation

Metrics: answer accuracy (LLM judge vs. gold; numbers within 1% count as correct), page Recall@5, MRR,
RAGAS faithfulness, abstention rate, p95 latency, cost per query.

Ablation rows, all scored on the same 100 held-out questions:
1. Dense only, fixed chunks (~800 tokens, 100 overlap)
2. + BM25 with RRF
3. + Reranker (top 30-50 candidates to top 5)
4. + Metadata filters
5. + Table-aware section chunks
6. + Contextual prefixes
7. + LangGraph router and self-check

Also: hand-grade 30 answers and report judge agreement; keep a failure log of 5 wrong answers per version
with the reason (wrong page, wrong year, misread table, arithmetic).

## Week-by-week plan

1. Data and eval set: load questions, split 50/100, parse PDFs page by page, extract metadata
2. Baseline + eval harness: fixed chunks, dense retrieval, one command writes the first ablation row
3. Hybrid search, reranker, metadata filters
4. Docling table-aware section chunking, contextual prefixes
5. LangGraph agent: router, parallel sub-queries, Python calc tool, numeric self-check, abstention
6. FastAPI `/ask`, Docker Compose, final held-out run, README with ablation table and demo GIF

Stretch: route numeric questions to the SEC XBRL API (data.sec.gov companyfacts).
v2: access control with information barriers (leak test suite must report 0 leaks), XBRL routing, multi-year/multi-company comparisons.

## Working rules

- Never let the LLM do arithmetic; use the Python tool.
- Every number in an answer must appear in a retrieved chunk, or the agent retries once and then abstains.
- Cache embeddings and LLM answers per config to keep eval runs cheap.
- Do not commit PDFs, API keys or `.env` files.
- Get a step running end to end before polishing it.
