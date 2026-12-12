# NyayaKhoj (न्यायखोज)

**Discover precedents. Understand judgments. Trace every answer.**

NyayaKhoj is an AI-assisted legal research prototype built on Indian High Court orders and judgments. It combines deterministic page-anchored PDF ingestion, keyword search (`BM25`), semantic retrieval (`Google Gemini` + `FAISS`), Reciprocal Rank Fusion (`RRF`) hybrid retrieval, and citation-verified question answering (`Groq`) so every returned claim traces back to exact source documents and physical PDF page numbers.

> **Research Disclaimer:** NyayaKhoj is a final-year academic research prototype, not a substitute for professional legal advice or comprehensive commercial legal databases. All 30 ingested PDFs currently carry conservative unverified classifications (`document_type = "unknown"`, `commercial_status = "candidate"`).

---

## Problem Statement

General-purpose LLMs frequently hallucinate Indian case citations, conflate judicial findings with party arguments, or detach quotes from verifiable page locations. Conversely, pure keyword search struggles with doctrinal phrasing, while pure dense retrieval can miss exact statutory section numbers or case identifiers (e.g., `O.M.P. (COMM) 217/2022`, `Section 29A`). NyayaKhoj addresses both problems by separating PostgreSQL document provenance from rebuildable sparse/dense indexes and enforcing deterministic post-generation citation verification with explicit abstention.

## Main Contributions & Features

- **Page-Anchored PDF Ingestion (`PyMuPDF` + `PostgreSQL`):** Extracts 1-based physical PDF pages preserving both `raw_text` and whitespace-normalized `clean_text`, with exact `passage_page_spans` character offsets across multi-page passages (`30` PDFs, `220` physical pages, `112` passages, `314` span mappings).
- **Conservative Classification Provenance:** Refuses heuristic judgment labeling; maintains `document_type = "unknown"` and `commercial_status = "candidate"`/`"unverified"` alongside versioned `document_metadata` provenance.
- **Three-Mode Retrieval Engine:**
  - **BM25 (`rank-bm25`):** Custom `legal-alnum-v1` tokenization preserving compound case and section identifiers.
  - **Semantic (`faiss-cpu` + `google-genai`):** L2-normalized `gemini-embedding-001` (`768`-dim) float32 vectors stored in PostgreSQL `BYTEA` and indexed in `IndexIDMap2(IndexFlatIP)` mapped to immutable passage IDs.
  - **Hybrid RRF (`k = 60`):** Rank-based fusion combining sparse and dense rankings without mixing incompatible raw score scales, backed by checksum-based staleness checks.
- **Grounded Legal QA & Deterministic Citation Verification (`Groq`):** Fits top passages within an explicit TPM budget (`<= 7,400` estimated tokens for `8,000` TPM `openai/gpt-oss-120b`), isolates judgment text as untrusted evidence, validates every citation's ID, passage ID, physical page span, and **exact verbatim substring**, and forces abstention (`abstained = true`) when no verified citations remain.
- **Research UI (`React` + `TypeScript` + `Vite` + `Tailwind CSS`):** Provides backend health monitoring, retrieval mode/depth controls, abstention and fallback disclosures, verified citation cards, and score breakdowns.

## Architecture Overview

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md), [docs/EVALUATION.md](docs/EVALUATION.md), and [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for full details and the system Mermaid diagram.

## Technology Stack

| Layer | Technology |
| --- | --- |
| **Backend API** | Python, FastAPI, Uvicorn, Pydantic v2 |
| **Persistence & Migrations** | PostgreSQL, SQLAlchemy 2.x (Repository pattern), psycopg3, Alembic |
| **PDF & Chunking** | PyMuPDF (`pymupdf`), deterministic sentence/page-aware chunker |
| **Retrieval** | `rank-bm25`, `faiss-cpu`, Google Gemini Embeddings (`gemini-embedding-001`, 768 dims), RRF (`k=60`) |
| **Grounded QA** | Groq SDK (`openai/gpt-oss-120b`, structured JSON + deterministic substring verifier) |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS |

## Repository Structure

```text
Final_year_project/
├── backend/                 # FastAPI app, DB models/repositories, ingestion, retrieval, generation, CLI, tests
├── frontend/                # React + TypeScript + Vite research UI
├── Dataset/                 # Read-only 30 curated PDFs, candidate CSVs, download logs
├── AWS dataset/             # Read-only AWS Open Data Parquet metadata (1.71M rows, gitignored binaries)
├── data/
│   ├── indexes/             # Rebuildable BM25 and FAISS artifacts + manifests
│   ├── ingestion_reports/   # Ingestion JSON run reports
│   └── evaluation/          # Curated 10-query benchmark, manual QA judgments, CSV/JSON results
├── docs/                    # ARCHITECTURE.md, METHODOLOGY.md, EVALUATION.md, LIMITATIONS.md
└── scripts/                 # Read-only dataset exploration & acquisition scripts
```

## Setup & Usage Instructions

### Prerequisites
- Python 3.11+ (tested on Python 3.14), Node.js 18+, PostgreSQL 15+ (tested on PostgreSQL 19).
- API keys for **Groq** (`GROQ_API_KEY`) and **Google Gemini** (`GEMINI_API_KEY` / `EMBEDDING_API_KEY`).

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
# Configure DATABASE_URL, DATASET_ROOT, GEMINI_API_KEY, and GROQ_API_KEY in backend/.env
alembic upgrade head
```

### 2. Ingestion, Indexing & Running the Server

```powershell
# Inspect/run idempotent PDF ingestion (optional if already ingested)
python cli/run_ingestion.py --all

# Generate embeddings & build rebuildable BM25/FAISS indexes
python cli/build_indexes.py --all --embed-missing

# Start FastAPI backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Frontend Setup

```powershell
cd frontend
npm install
copy .env.example .env
npm run dev
```

### 4. Reproducible Evaluation

```powershell
# Re-run retrieval evaluation across BM25, Semantic, and Hybrid RRF + export CSVs
backend\.venv\Scripts\python.exe backend\cli\run_evaluation.py

# Refresh QA CSV from PostgreSQL audit logs without invoking external embedding/LLM APIs
backend\.venv\Scripts\python.exe backend\cli\run_evaluation.py --skip-retrieval
```

## Dataset Attribution

Corpus documents and metadata originate from the **Indian High Court Judgments** dataset on AWS Open Data (`s3://indian-high-court-judgments`), licensed under **CC-BY-4.0**. Thirty PDFs (`18` High Court of Delhi, `12` Madras High Court, years `2024–2025`) are evaluated in read-only mode from `Dataset/`.

## Evaluation Summary (`nyayakhoj_eval_v1`)

Across `7` manually labeled answerable / partially answerable queries (`top_k = 10`) and `3` out-of-corpus negative controls (`N = 10` total queries; full tables in [docs/EVALUATION.md](docs/EVALUATION.md)):

- **Retrieval (Passage-Level):** Hybrid RRF (`k=60`) achieved the highest **Recall@5 (`0.7364`)**, **Recall@10 (`0.8690`)**, and **nDCG@10 (`0.8337`)**, compared to Semantic (`0.7007` / `0.8155` / `0.8248`) and BM25 (`0.5765` / `0.8070` / `0.8201`), while BM25 led slightly on Passage MRR (`0.9286` vs `0.9048`).
- **Retrieval (Document-Level):** Hybrid RRF reached **Doc nDCG@10 = `0.9707`**, **Doc MRR = `1.0000`**, and **Doc Recall@5 = `0.9286`**; Semantic led **Doc Recall@10 = `0.9524`**.
- **Grounded QA & Abstention (`8` evaluated cases):** All `3/3` out-of-corpus negative controls correctly abstained with `0` citations; all `10/10` persisted verified citations across completed turns matched exact PostgreSQL substrings and physical PDF page spans (`100%`); `1/5` answerable turns (`Q04` Patent remand) failed with Groq `HTTP 400` completion-token exhaustion under strict JSON schema validation.

## Key Limitations

- Small `30`-PDF corpus restricted to High Court of Delhi and Madras High Court (`2024–2025`), containing procedural/interim orders alongside merits decisions, all unverified (`unknown` / `candidate`).
- Character-based chunking (`~4` chars/token) without an OCR fallback for scanned image PDFs.
- Free-tier API throughput and token limits (`30,000` TPM Gemini embeddings; `8,000` TPM Groq `openai/gpt-oss-120b`), plus sensitivity of reasoning JSON generation to `1,536` completion tokens.
- Exact-substring citation checks guarantee provenance, not full logical entailment; evaluation uses a small `10`-query curated sample.

## Screenshots

*UI screenshots are not committed to the repository in this phase. Verified UI smoke tests (health indicator, BM25/Hybrid search results, grounded citations, and abstention display) are available locally upon running the Vite frontend.*
