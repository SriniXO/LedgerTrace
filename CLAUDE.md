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
