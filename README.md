<div align="center">

# LedgerTrace

</div>

LedgerTrace is a retrieval-augmented generation (RAG) system that answers natural-language questions over SEC filings (10-K, 10-Q, 8-K, earnings releases) with **page-level citations** and **measured accuracy**. It uses only pre-trained models, with no fine-tuning.

Finding one figure in a 300-page filing by hand takes 10 to 20 minutes. General-purpose chatbots answer fast but often give wrong numbers, figures from the wrong fiscal year, or claims with no source. LedgerTrace answers in seconds, cites the exact page for every claim, does arithmetic in Python instead of in the LLM, checks that every number in the answer appears in the evidence, and **abstains instead of guessing**. Accuracy is reported against the public [FinanceBench](https://github.com/patronus-ai/financebench) benchmark, so users know how far to trust it.

<div>

## What It Does

- **Structure-Aware Chunking:** Page-bounded chunks that keep financial tables whole, with the table header repeated on every table chunk and section tags (Item 1A, 7, 8).
- **Hybrid Retrieval:** bge-m3 dense vectors and BM25 sparse vectors in Qdrant, fused with Reciprocal Rank Fusion (RRF), then reranked by a cross-encoder (bge-reranker-v2-m3).
- **Metadata Filters:** Company and fiscal period read from the question, so near-identical filings from different years are not confused.
- **LangGraph Agent:** Query router (numeric / narrative / multi-part), multi-part question splitting, a Python calculator for growth, ratios and margins, a numeric self-check with one query-rewrite retry, and abstention.
- **Page Citations:** Every answer cites numbered sources that map to a filing and a page, checked against FinanceBench's evidence pages.
- **Measured Accuracy:** An evaluation harness runs one config per ablation row and reports accuracy, abstention rate, page Recall@5, MRR, latency and tokens.
- **Free to Run:** Embeddings and reranker run locally on CPU; the LLM is Groq's free tier, with every call cached and 429s retried.

</div>

## Documentation

<div align="center">

[API Endpoints](docs/ENDPOINTS.md) |
[Data Sources](docs/SOURCES.md) |
[Project Plan](docs/TODO.md) |
[Contributor Guide](CLAUDE.md)

</div>

## Tech Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Model_Wrappers-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Dense_%2B_Sparse-DC244C?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-F55036?style=flat-square)
![gpt-oss](https://img.shields.io/badge/Model-gpt--oss--20b-6366F1?style=flat-square)
![bge-m3](https://img.shields.io/badge/Embeddings-bge--m3-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![bge-reranker](https://img.shields.io/badge/Reranker-bge--reranker--v2--m3-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-PDF_Parsing-0A66C2?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-166_passing-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![FinanceBench](https://img.shields.io/badge/Benchmark-FinanceBench-059669?style=flat-square)
![React](https://img.shields.io/badge/React-Frontend_(planned)-61DAFB?style=flat-square&logo=react&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

</div>

## How It Works

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -->|filters: company + period| S[Hybrid search<br/>bge-m3 + BM25, RRF]
    S --> RR[Reranker<br/>top 30 → 5]
    RR --> A[Groq LLM<br/>answer from context only]
    A --> C{Numeric self-check}
    C -->|every number found| OK[Answer + page citations]
    C -->|unsupported number| RW[Rewrite query, retry once]
    RW --> S
    C -->|still unsupported| AB[Cannot answer]
```

Offline, each filing is parsed page by page with PyMuPDF, cut into chunks (tables kept whole), embedded once with bge-m3 and stored in Qdrant with its company, period, section and page.

## Repository Layout

```text
LedgerTrace/
  backend/
    app/
      ingest/          PDF parsing, doc-name metadata, fixed and section/table chunking
      retrieval/       embeddings, Qdrant index, BM25, RRF, reranker, metadata filters, query rewrite
      llm/             Groq wrapper (cache + rate-limit retries) and answer prompt
      agent/           LangGraph graph: router, calculator, self-check
      api/             FastAPI app (/health, /llm/test, /ask)
    eval/              run_eval.py, scoring, faithfulness, configs/ (one YAML per ablation row), results/
    scripts/           download, split, parse, chunk, embed, index, extract tables, failure reports
    notebooks/         embed_chunks_colab.ipynb (embed the corpus on a free Kaggle/Colab GPU)
    tests/             pytest suite (see docs/TESTS.md)
    environment.yml    conda environment
  frontend/            React + Vite (Ask page and Eval Results page, in progress)
  data/                FinanceBench files, PDFs, processed pages and chunks (git-ignored), splits (committed)
  docs/                endpoints, tests, data sources, project plan
  docker-compose.yml   Qdrant
  start.cmd            Windows: start Qdrant + the API in one step
```

## Prerequisites

- Miniconda (Python 3.11)
- Docker Desktop (for Qdrant)
- A free Groq API key from [console.groq.com](https://console.groq.com) (each team member uses their own)
- About 5 GB of disk for model files, and a laptop CPU is enough (no GPU needed)

## Local Setup

Create the conda environment (named `rbac` here, which is what `start.cmd` expects):

```bash
conda env create -f backend/environment.yml -n rbac
conda activate rbac
```

Create your `.env` in the repo root from the example:

```bash
cp .env.example .env
```

## Environment

```env
# LLM: Groq free tier. Never share or commit your key.
GROQ_API_KEY=your-groq-key
# Optional: override the default model (Groq retires models; check the console)
# GROQ_MODEL=openai/gpt-oss-20b

# Qdrant
QDRANT_URL=http://localhost:6333
# Optional: keep the Qdrant database outside the repo (e.g. outside OneDrive)
# QDRANT_STORAGE_DIR=D:/qdrant_storage

# Optional: where Hugging Face model files go (bge-m3 + reranker, ~4 GB)
# HF_HOME=D:/hf_cache

# Optional: retrieval + LLM settings /ask uses by default (a name in backend/eval/configs/)
# ASK_CONFIG=04_hybrid_rerank_filter
```

## Build the Data and Index

Run from `backend/`. PDFs and generated files are git-ignored, so each person builds them once:

```bash
python -m scripts.download_data           # FinanceBench questions + the 84 filings they use (~166 MB)
python -m scripts.parse_pdfs              # page text -> data/processed/
python -m scripts.check_evidence_pages    # check evidence pages line up with parsed pages
python -m scripts.chunk_docs              # fixed 800/100 chunks (add --kind section [--prefix] for rows 5-6)
python -m scripts.embed_chunks --verify 5 # check cached vectors (embed on Kaggle with notebooks/embed_chunks_colab.ipynb, or --embed on CPU overnight)
docker compose up -d qdrant               # from the repo root
python -m scripts.build_index --recreate  # load chunks + vectors into Qdrant
```

Embedding the corpus on a laptop CPU takes about 8.6 hours; on a free Kaggle T4 GPU it takes 39 minutes. The vectors are cached, so unchanged chunks are never embedded again.

## Running Locally

On Windows, one step starts Qdrant and the API (Ctrl+C stops both):

```bash
start.cmd
```

Or by hand:

```bash
docker compose up -d qdrant               # from the repo root
cd backend
uvicorn app.api.main:app --reload --port 8000
```

The app runs on:
* API: `http://localhost:8000` (interactive docs at `http://localhost:8000/docs`)
* Qdrant dashboard: `http://localhost:6333/dashboard`

## Asking a Question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "By how much did Pepsico increase its unsecured five year revolving credit agreement on May 26, 2023?"}'
```

```json
{
  "answer": "$400 million ... an increase of $400 million [2].",
  "abstained": false,
  "citations": [{"doc_name": "PEPSICO_2023_8K_dated-2023-05-30", "page": 1, "page_label": 2}],
  "sources": [{"n": 1, "doc_name": "...", "page": 1, "text": "..."}],
  "config": "04_hybrid_rerank_filter",
  "model": "openai/gpt-oss-20b",
  "cached": false,
  "latency_ms": 45345.1
}
```

Optional fields: `"agent": true` runs the LangGraph agent, and `"config": "01_dense_fixed"` picks another eval config (much faster: no reranker). `page` is zero-based like FinanceBench; `page_label` is the page number people see.

## API Overview

```text
GET  /health       server is up (no AI call)
GET  /llm/test     Groq LLM is reachable
POST /ask          question -> answer with page citations
```

See [docs/ENDPOINTS.md](docs/ENDPOINTS.md).

## Evaluation

Dataset: the 150 open-source [FinanceBench](https://github.com/patronus-ai/financebench) questions (50 per question type) over 84 filings, split into **50 tune** and **100 held-out** questions (seed 42). Prompts, thresholds and configs are tuned only on the 50; the 100 are used once, for the final table.

```bash
cd backend
python -m eval.run_eval --config 01_dense_fixed --split tune --retrieval-only   # Recall@5 + MRR, no LLM calls
python -m eval.run_eval --config 04_hybrid_rerank_filter --split tune           # + answer accuracy
python -m eval.run_eval --config 07_agent --split tune --faithfulness           # + faithfulness
python -m eval.make_table --split tune                                          # ablation table (md + csv)
python -m scripts.retrieval_failures                                            # sort misses: wrong page / filing / company
```

Scoring: numeric answers match within 1%; text answers are judged by the LLM; retrieval is page-level Recall@5 and MRR against FinanceBench evidence pages.

### Ablation (tune split, in progress)

Each row adds one component and is a config change, not a code change.

| Row | Config | What it adds | Recall@5 | MRR | Accuracy |
|---|---|---|---|---|---|
| 0 | `00_gold_stub` | gold evidence pages (upper bound, not a real row) | 1.000 | 1.000 | |
| 1 | `01_dense_fixed` | bge-m3 dense search, fixed 800-token chunks | 0.380 | 0.288 | pending |
| 2 | `02_hybrid_fixed` | + BM25, fused with RRF | 0.320 | 0.245 | pending |
| 3 | `03_hybrid_rerank` | + cross-encoder reranker | pending | | |
| 4 | `04_hybrid_rerank_filter` | + company / period filters | pending | | |
| 5 | `05_section_chunks` | + section and table-aware chunks | pending | | |
| 6 | `06_contextual_prefix` | + `[company \| type \| period \| section]` prefix | pending | | |
| 7 | `07_agent` | + LangGraph agent (router, calculator, self-check) | pending | | |

What row 1 shows: 24 of 50 questions find the right filing but the wrong page, so ranking pages inside a filing is the main problem. Dense search with metadata filters alone reaches Recall@5 0.48 in a quick check. Full numbers land in `backend/eval/results/ablation_tune.md`.

## Tests

```bash
cd backend
python -m pytest
```

166 tests, no real LLM calls (Groq is faked) and no Docker needed (Qdrant runs in memory). See [docs/TESTS.md](docs/TESTS.md) for what each file checks.

## Groq Free-Tier Limits

RAG prompts are large (5 chunks of ~800 tokens), so tokens-per-minute and per-day limits bind first:
- Every LLM call is cached on disk (keyed by model, prompt and settings), so reruns cost no tokens.
- HTTP 429 is retried with backoff.
- Retrieval rows are tuned on Recall@5 and MRR, which need no LLM calls.
- Long eval runs are split across team members (each on their own key) or across days.

## Safety Notes

- The LLM answers only from the retrieved pages and must cite them; with no supporting evidence it says "Cannot answer."
- Arithmetic is done in Python, not by the LLM.
- Every number in an agent answer must appear in a retrieved chunk; if it does not after one retry, the agent abstains.
- Answers can still be wrong: check the cited page before relying on a figure.
- FinanceBench PDFs are not redistributed here (the upstream license is not stated); `download_data` fetches them.

## Team

| | GitHub | Owns |
|---|---|---|
| Srinivasan | [SriniXO](https://github.com/SriniXO) | ingestion, retrieval, Qdrant, frontend |
| rshd123 | [rshd123](https://github.com/rshd123) | LLM, agent, evaluation, API |

## License

[MIT](LICENSE). FinanceBench: Islam et al., *FinanceBench: A New Benchmark for Financial Question Answering*, 2023 ([arXiv:2311.11944](https://arxiv.org/abs/2311.11944)).
