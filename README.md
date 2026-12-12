# NyayaKhoj (न्यायखोज)

**Discover precedents. Understand judgments. Trace every answer.**

NyayaKhoj is an evidence-grounded AI legal research platform built on Indian High Court orders and judgments. It combines deterministic PDF ingestion, keyword search (BM25), semantic vector search (Google Gemini embeddings + FAISS), Reciprocal Rank Fusion (RRF) hybrid retrieval, and citation-verified question answering (Groq) so every generated claim traces back to exact source documents and physical PDF page numbers.

## Core Capabilities

- **Page-Anchored PDF Ingestion**: Extracts physical 1-based pages from High Court PDFs via PyMuPDF and stores raw/normalized text, page-level character offsets, and chunked passages in PostgreSQL (`documents`, `document_metadata`, `document_pages`, `passages`, `passage_page_spans`, `ingestion_runs`).
- **Conservative Legal Classification**: Preserves original filenames and keeps unverified documents as `document_type=unknown` and `commercial_status=candidate`/`unverified` until reviewed.
- **Hybrid Retrieval Engine**:
  - **BM25 (`rank-bm25`)** with legal-aware tokenization for case numbers, sections, and party names.
  - **Semantic Search (`faiss-cpu` + `google-genai`)** using normalized `gemini-embedding-001` (768-dim) vectors mapped to immutable PostgreSQL passage IDs via `IndexIDMap2`.
  - **Hybrid RRF (`k=60`)** fusing sparse and dense rankings without mixing raw scores.
- **Grounded Legal QA & Citation Verification**: Calls Groq under a strict TPM token budget and runs deterministic post-generation checks—rejecting fabricated citation IDs, fabricated page numbers, or non-verbatim excerpts, and abstaining when verified evidence is insufficient.
- **Research Interface**: React + TypeScript + Vite + Tailwind CSS workspace displaying backend health, retrieval mode controls, grounded answers, abstention/fallback notices, verified citations, and ranked passages.

## Repository Structure

- `backend/` — FastAPI modular monolith (`app/core`, `app/db`, `app/ingestion`, `app/retrieval`, `app/generation`, `app/api`, `alembic/`, `cli/`, `tests/`)
- `frontend/` — React + TypeScript + Vite + Tailwind CSS research UI
- `Dataset/` — Curated 30-PDF High Court corpus, candidate CSVs, and download logs *(bulk Parquet dumps & local AWS CLI binaries excluded from Git via `.gitignore`)*
- `data/` — Rebuildable BM25/FAISS index artifacts and ingestion reports
- `scripts/` — Dataset exploration and acquisition scripts

## Quick Start

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
# Configure DATABASE_URL, GROQ_API_KEY, and GEMINI_API_KEY in backend/.env
alembic upgrade head
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend

```powershell
cd frontend
npm install
copy .env.example .env
npm run dev
```
