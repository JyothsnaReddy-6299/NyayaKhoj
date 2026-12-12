# NyayaKhoj Architecture

NyayaKhoj is a modular monolithic legal research platform designed to ingest Indian High Court judgment/order PDFs, preserve physical page provenance in PostgreSQL, support reproducible keyword, semantic, and hybrid retrieval, and generate evidence-grounded answers with deterministic citation verification.

## System Architecture Diagram

```mermaid
flowchart TD
    PDF["Read-Only PDF Corpus (Dataset/ & CSV Metadata)"] --> Ingest["Ingestion Pipeline (PyMuPDF + Text Cleaner + Chunker)"]
    Ingest --> PG[("PostgreSQL Source of Truth")]
    PG --> BM25Build["BM25 Index Builder (legal-alnum-v1)"]
    PG --> EmbSync["Embedding Sync Service (Gemini gemini-embedding-001)"]
    EmbSync --> PG
    PG --> FaissBuild["FAISS Index Builder (IndexIDMap2 + IndexFlatIP)"]
    BM25Build --> BM25Disk["data/indexes/bm25 (Rebuildable + Manifest)"]
    FaissBuild --> FaissDisk["data/indexes/faiss (Rebuildable + Manifest)"]

    User["Researcher UI (React + TypeScript + Vite + Tailwind)"] --> API["FastAPI Backend (/api/v1)"]
    API --> Retriever["HybridRetriever (BM25 / Semantic / RRF k=60)"]
    BM25Disk --> Retriever
    FaissDisk --> Retriever
    Retriever --> PG

    API --> QASvc["QAService (Budgeting & Orchestration)"]
    QASvc --> Retriever
    QASvc --> Prompt["PromptBuilder (Untrusted Delimited Evidence)"]
    Prompt --> Groq["Groq LLM (openai/gpt-oss-120b)"]
    Groq --> Verifier["Deterministic Citation Verifier"]
    PG --> Verifier
    Verifier --> Audit["QARepository Audit Log (qa_sessions, qa_turns, qa_citations)"]
    Verifier --> API
```

## Module Responsibilities

### 1. PDF Ingestion, Extraction, and Chunking (`backend/app/ingestion/`)
- **Manifest Discovery (`manifest_loader.py`):** Discovers PDFs under `DATASET_ROOT`, matches local filenames to candidate CSV metadata (`selected_30_commercial_candidates.csv`), computes SHA-256 checksums, and preserves conservative classification defaults (`document_type='unknown'`, `commercial_status='candidate'` or `'unverified'`).
- **Page Extraction (`pdf_extractor.py`) & Cleaning (`text_cleaner.py`):** Extracts text page by page using PyMuPDF starting at physical page `1`. Stores both `raw_text` and whitespace-normalized `clean_text` per physical page. Pages with no extractable text are recorded as `empty`, failures are recorded per document/page without aborting remaining PDFs, and low/no-text PDFs set `needs_ocr=True`.
- **Page-Aware Chunking (`chunker.py`):** Uses deterministic character-based bounds (`~700–900` tokens approximated at `4` chars/token: `MIN_CHUNK_CHARS=2800`, `TARGET_CHUNK_CHARS=3200`, `MAX_CHUNK_CHARS=3600`, `OVERLAP_CHARS=500`), splitting preferentially on sentence boundaries while preserving exact `passage_page_spans` offsets back to every contributing physical page.
- **Idempotency (`pipeline.py`):** Records `ingestion_runs`, skips unchanged PDFs by SHA-256 hash, and safely reprocesses modified PDFs without creating duplicate pages or passages.

### 2. PostgreSQL Source of Truth (`backend/app/db/`)
All application SQL lives inside repository classes (`backend/app/db/repositories/`), with migrations managed via Alembic (`backend/alembic/`):
- `ingestion_runs`: Tracks batch run counts (`documents_discovered`, `documents_processed`, `documents_skipped`, `documents_failed`) and status.
- `documents`: Stores immutable UUID PKs, original/local filenames, relative paths, SHA-256 hash, court, year, bench, page count, `needs_ocr`, and conservative status fields (`document_type`, `commercial_status`, `is_human_reviewed`).
- `document_metadata`: Versioned structured legal metadata (`version`, `is_current`, `field_provenance_json` JSONB, judges, statutes, issues).
- `document_pages`: 1-based physical pages with `raw_text`, `clean_text`, `page_char_count`, and `extraction_status`.
- `passages`: Immutable integer primary keys (`id`), `content`, `content_hash`, `chunk_index`, and document-stream character bounds (`start_char`, `end_char`).
- `passage_page_spans`: Many-to-many span mapping between `passages.id` and `document_pages.id` with exact passage-relative and page-relative character offsets.
- `passage_embeddings`: Stores float32 vectors (`BYTEA`) keyed uniquely by `(passage_id, content_hash, provider, model, dimensions)`.
- `qa_sessions`, `qa_turns`, `qa_citations`: Audit logs for QA requests, retrieved passage IDs, model metadata, latency, abstention flags, and verified citations.

### 3. Rebuildable Retrieval Indexes (`backend/app/retrieval/`)
- **BM25 (`bm25_index.py`):** Uses `rank_bm25.BM25Okapi` with custom `legal-alnum-v1` tokenization preserving compound case/section identifiers (e.g., `217/2022`, `o.m.p`) alongside split alphanumeric parts. Persisted with `manifest.json` under `data/indexes/bm25/`.
- **Embeddings & FAISS (`embeddings/`, `faiss_index.py`):** Abstract `EmbeddingProvider` interface implemented by `GeminiEmbeddingProvider` (`gemini-embedding-001`, 768 dims, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`). Vectors are L2-normalized and stored in `faiss.IndexIDMap2(faiss.IndexFlatIP)` mapped directly to PostgreSQL `passages.id`. Both BM25 and FAISS validate `corpus_checksum` and `passage_count` in their manifests to reject stale indexes rather than silently serving outdated rankings.
- **Hybrid RRF (`hybrid_retriever.py`):** Fuses BM25 and FAISS rankings strictly by rank via Reciprocal Rank Fusion (`k=60`), preserves individual component ranks and scores, and hydrates full document/page provenance from PostgreSQL.

### 4. Grounded Legal QA & Deterministic Citation Verification (`backend/app/generation/`)
- **Budgeted Prompting (`prompt_builder.py`):** Estimates prompt + completion tokens (`GROQ_REQUEST_BUDGET=7400`, `GROQ_MAX_TOKENS=1536`) to stay under the configured `GROQ_TPM_LIMIT=8000` ceiling, fitting top passages (`top_k=3` default) and splitting them into numbered verbatim lines (`1: "..."`) wrapped in untrusted-evidence delimiters to resist prompt injection.
- **Groq Structured Output (`groq_client.py`):** Calls Groq (`openai/gpt-oss-120b`, `temperature=0.1`) with Pydantic JSON schema validation (`GeneratedAnswerDraft`).
- **Deterministic Verifier (`citation_verifier.py`):** Validates every LLM citation against supplied evidence and PostgreSQL records:
  1. `citation_id` must belong to the supplied evidence map (`E1`, `E2`, ...).
  2. `passage_id` must match the mapped PostgreSQL passage.
  3. Reported `page_numbers` must be a non-empty subset of PostgreSQL `passage_page_spans` pages.
  4. `supporting_excerpt` must have `>= 10` non-whitespace characters and appear as an **exact substring** of `passage.content`.
  5. All document/page citation metadata is constructed exclusively from PostgreSQL, never LLM strings.
- **Abstention Logic:** Rejected citations are stripped; if zero verified citations remain—or if the model explicitly abstains—the response returns `abstained=True` with `citations=[]`.

### 5. API & Frontend (`backend/app/api/v1/`, `frontend/`)
- **FastAPI Endpoints:** `GET /api/v1/health`, `POST /api/v1/search`, `POST /api/v1/qa`.
- **Research UI:** Built with React, TypeScript, Vite, and Tailwind CSS. Supports retrieval mode selection (`bm25`, `semantic`, `hybrid`), depth selection (`top_k`), explicit abstention/fallback disclosure, verified citation inspection, and retrieved passage score breakdowns.
