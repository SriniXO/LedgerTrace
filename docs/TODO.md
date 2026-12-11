# LedgerTrace TODO: phases for 2 people

| Person | GitHub | Owns (code) |
|---|---|---|
| **A: Srinivasan** | [SriniXO](https://github.com/SriniXO) | Data in → search out: `backend/app/ingest/`, `backend/app/retrieval/`, Qdrant, `frontend/` |
| **B: rshd123** | [rshd123](https://github.com/rshd123) | Answer out → score: `backend/app/llm/`, `backend/app/agent/`, `backend/eval/`, `backend/app/api/` |

Swap names or areas if you prefer; keep one owner per folder.

## Rules that prevent merge conflicts in this file

1. **Edit only your own section** (`## A tasks` or `## B tasks`). To ask the other person for something, open a GitHub issue or tell them; don't edit their section.
2. **One task per line, never reorder, never delete.** Tick `[ ]` → `[x]`, or add `(dropped: reason)` at the end of the line.
3. **New tasks go at the bottom of your own section**, under the matching phase, above the next phase heading.
4. **Shared sections** (`Interfaces`, `Sync points`, `Decisions`) change only when you've agreed together, in a commit of their own, done by one person.
5. `git pull` before you edit this file, and commit TODO changes **separately** from code (`git commit -m "todo: ..."`).
6. Same idea for code: edit files outside your folders (`CLAUDE.md`, `config.py`, `environment.yml`, `docker-compose.yml`, `.env.example`) in small separate commits, and tell the other person.

Task IDs: `A2.3` = person A, phase 2, task 3. Use them in commit messages and PR titles.

---

## Interfaces (shared: agree on these first so both can work in parallel)

- [ ] **Chunk** (A produces, B consumes): `doc_name, company, period, filing_type, section, page (0-based), chunk_type, text, access_groups`
- [ ] **`retrieve(question: str, cfg: dict) -> list[Chunk]`** in `backend/app/retrieval/`, top 5 with scores. Until A's version is ready, B uses a stub that returns the gold evidence pages.
- [ ] **Eval config YAML** (B owns the format, A's retrieval keys live under `retrieval:`), e.g. `chunking`, `dense`, `bm25`, `reranker`, `metadata_filter`, `contextual_prefix`, `agent`, `llm.model`
- [ ] **Results file**: one JSON per run in `backend/eval/results/{config}_{split}.json` (metrics + per-question rows)

## Sync points (both)

| When | What | Done |
|---|---|---|
| Start of Phase 2 | Agree on the interfaces above (30 min call) | [ ] |
| End of Phase 2 | First end-to-end run: row 1 of the ablation table | [ ] |
| End of Phase 3 | Rows 2–4; review 5 failure cases together | [ ] |
| End of Phase 4 | Rows 5–6 | [ ] |
| End of Phase 5 | Row 7; hand-grade 30 answers together (15 each) | [ ] |
| Phase 6 | Final held-out run of all 7 rows, README, demo | [ ] |

## Decisions (shared)

- [x] LLM: Groq (free tier), each person uses their own key
- [x] Embeddings: BAAI/bge-m3 (local); reranker: BAAI/bge-reranker-v2-m3 (local)
- [ ] Where `sources.csv` lives: `data/` or `docs/`
- [ ] Hosting (to be decided)
- [ ] Access control / RBAC (to be decided; after v1)

---

## A tasks (Srinivasan)

### Phase 1: data and evaluation set
- [x] A1.1 Verify downloaded data against FinanceBench (raw, 84 PDFs, processed pages): all match
- [x] A1.2 Write data source links (`SOURCES.md`, `sources.csv`)

### Phase 2: baseline retrieval
- [x] A2.1 Fixed-size chunking: ~800 tokens, 100 overlap, sized with the bge-m3 tokenizer (`ingest/chunk.py`)
- [ ] A2.2 bge-m3 embeddings with on-disk cache, normalized (`retrieval/embed.py`)
- [ ] A2.3 Qdrant collection (cosine, 1,024-dim) + indexing script with chunk metadata (`retrieval/index.py`, `scripts/build_index.py`)
- [ ] A2.4 `retrieve()` dense-only, top 5 (`retrieval/search.py`)
- [ ] A2.5 Retrieval-only metrics on the tune split: page Recall@5 and MRR (no LLM calls)

### Phase 3: hybrid search and reranking
- [ ] A3.1 BM25 sparse vectors in Qdrant
- [ ] A3.2 RRF fusion of dense + BM25 → row 2 retrieval scores
- [ ] A3.3 bge-reranker-v2-m3 over top 30–50 → keep 5 → row 3 retrieval scores
- [ ] A3.4 Metadata filters: company + period from the question → row 4 retrieval scores
- [ ] A3.5 Save 5 retrieval failures per row (wrong page / wrong year)

### Phase 4: table-aware chunking
- [ ] A4.1 Docling table extraction; keep tables whole with headers on every table chunk
- [ ] A4.2 Section chunking (Item 1A, 7, 8) instead of fixed size → row 5
- [ ] A4.3 Contextual prefixes `[3M | 10-K | FY2018 | Item 8 | ...]` → row 6
- [ ] A4.4 Re-check the 8 weak table evidence pages (CORNING, CVSHEALTH, BESTBUY, BLOCK)

### Phase 5: support the agent
- [ ] A5.1 `retrieve()` accepts sub-queries and filters from B's router
- [ ] A5.2 Query-rewrite retrieval path for the self-check retry

### Phase 6: frontend and packaging
- [ ] A6.1 React + Tailwind Ask page: question → answer with page citations
- [ ] A6.2 Eval Results page: ablation table from `eval/results/`
- [ ] A6.3 Index build documented and reproducible in one command

### A notes

**A2.1 finished (2026-12-10): fixed-size chunking**
- Code: `backend/app/ingest/chunk.py` (chunker), `backend/scripts/chunk_docs.py` (run it: `python -m scripts.chunk_docs [--size 800] [--overlap 100] [--force]`), `backend/tests/test_chunk.py` (13 tests).
- Output: `data/processed/chunks/fixed_800_100.jsonl` (git-ignored, ~49 MB, re-create with the script): 17,584 chunks from 84 filings; tokens per chunk mean 553, median 561, max 800.
- **Chunks never cross a page break.** An average page is ~830 bge-m3 tokens, about one chunk, so page-crossing windows would make most chunks ambiguous between two pages. Page-bounded chunks give exact citations and a plain yes/no page-level Recall@5. A page of at most 800 tokens is one chunk; a longer page is split into equal windows with ~100 tokens overlap (5,636 pages split); empty pages are skipped.
- All 168 evidence pages of the 150 questions have at least one chunk. 49 chunks are under 20 tokens (near-empty pages); kept.
- Chunk record (for B): `chunk_id` (`{doc_name}::fixed_800_100::{n}`), `doc_name, company, period, year, quarter, filing_type, sector, section, page, chunk_type, chunker, n_tokens, text, access_groups`. `page` is one zero-based page (matches `evidence_page_num`); `section` is null until A4.2; `chunk_type` is `"text"`; `access_groups` is `[]` (unrestricted, RBAC undecided). Text is cut exactly from the page text, never rewritten.
- Env: the bge-m3 tokenizer needs `transformers` (no torch yet). Still to add to `environment.yml` in its own commit.

<!-- A: add notes and new tasks above this line in the right phase -->

---

## B tasks (rshd123)

### Phase 1: data and evaluation set
- [x] B1.1 Download script: FinanceBench files + the 84 needed PDFs
- [x] B1.2 Stratified 50/100 split, seed 42 (`data/splits/`)
- [x] B1.3 Page-by-page parsing with PyMuPDF + metadata from doc names
- [x] B1.4 Evidence-page check and tests

### Phase 2: LLM and evaluation harness
- [x] B2.1 Switch `.env.example` and `config.py` from Anthropic/OpenAI to Groq (`GROQ_API_KEY`, `GROQ_MODEL`)
- [x] B2.2 Groq wrapper: temperature 0, response cache on disk, retry with backoff on HTTP 429 (`llm/`)
- [x] B2.3 Answer prompt: answer only from context, cite pages, say "cannot answer" otherwise
- [x] B2.4 `eval/run_eval.py --config X --split tune|test`: accuracy, Recall@5, MRR, p95 latency, tokens
- [x] B2.5 Numeric match within 1% + LLM judge for text answers
- [ ] B2.6 `eval/configs/01_dense_fixed.yaml` → row 1 (with A2.4)

### Phase 3: score the retrieval rows
- [ ] B3.1 Configs 02–04 and answer-accuracy runs for rows 2–4 (tune split)
- [ ] B3.2 Results → ablation table script (markdown + CSV)

### Phase 4: score the chunking rows
- [ ] B4.1 Configs 05–06 and accuracy runs for rows 5–6
- [ ] B4.2 Accuracy broken down by question type (numeric vs. text)

### Phase 5: LangGraph agent
- [ ] B5.1 Router node: numeric / narrative / multi-part
- [ ] B5.2 Split multi-part questions into sub-queries, run in parallel
- [ ] B5.3 Python calculation tool (growth, ratios, margins)
- [ ] B5.4 Self-check: every number in the answer must appear in a retrieved chunk; retry once, then abstain
- [ ] B5.5 Track abstention rate → row 7
- [ ] B5.6 RAGAS faithfulness

### Phase 6: API and final run
- [ ] B6.1 FastAPI `/ask`: answer, citations with pages, latency
- [ ] B6.2 Add the API service to `docker-compose.yml`
- [ ] B6.3 Final run of all 7 configs on the 100 held-out questions (split with A if rate limits bite)

### B notes

**B2.1–B2.5 finished (2026-12-11): LLM + eval harness**
- Groq retired Llama 3.1 8B; default model is now `openai/gpt-oss-20b` (`GROQ_MODEL` in `.env` overrides; pinned in each eval config).
- Code: `app/llm/client.py` (wrapper: temp 0, disk cache in `.cache/llm/`, Groq SDK retries 429), `app/llm/answer.py` (prompt; LLM cites numbered sources `[1]`, code maps them to `doc_name` + `page`; abstains with "Cannot answer."), `eval/scoring.py` (1% numeric match for the 52 number-only gold answers, LLM judge for the rest, page Recall@k + reciprocal rank), `eval/retrievers.py`, `eval/run_eval.py`.
- **For A:** the eval calls `retrieve(question: str, cfg: dict) -> list[chunk]` from `app.retrieval` (best first; needs `doc_name`, `page`, `text`, optional `score`). `cfg` is the config's `retrieval:` block, so its keys are yours. Recall@5/MRR live in `eval/scoring.py:retrieval_metrics`; reuse it for A2.5.
- `00_gold_stub.yaml`: stand-in retriever returning the gold evidence pages (upper bound, not a table row). `01_dense_fixed.yaml` is ready and switches to `retriever: real`; it runs as soon as A2.4 lands.
- Run: `python -m eval.run_eval --config 00_gold_stub --split tune [--limit 5] [--retrieval-only]`. First 5 tune questions on the stub: accuracy 0.4, 1 abstention, ~11k tokens. Failures seen: arithmetic error (→ B5.3 calculation tool), over-abstaining when the question allows "metric not relevant" (prompt tuning, tune split only).

<!-- B: add notes and new tasks above this line in the right phase -->

---

## Together (Phase 6)
- [ ] README: problem, architecture diagram, ablation table, judge agreement, failure examples, how to run
- [ ] Demo GIF and resume bullets with real numbers
