# NyayaKhoj Methodology

## 1. Dataset Source and Attribution

NyayaKhoj uses records originating from the **Indian High Court Judgments** open dataset hosted on AWS Open Data (`s3://indian-high-court-judgments`), licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.

- **Attribution:** *Indian High Court Judgments Dataset* via AWS Open Data Registry (CC-BY-4.0). Original High Court orders and judgments remain public court records from the respective High Courts of India.
- **Raw Metadata Inventory:** The workspace `AWS dataset/` directory holds 33 Parquet metadata files spanning 2015–2025 across three court series (`High Court of Delhi`, `Madras High Court`, and `Madurai Bench`, totaling 1,718,745 metadata rows in `Dataset/dataset_year_report.csv`).
- **Selected Subset (`Dataset/selected_30_commercial_candidates.csv`):** A curated research subset of **30 PDFs** from 2024–2025 (**18 from High Court of Delhi**, **12 from Madras High Court**), read-only during all indexing and evaluation phases.

## 2. Conservative Document Classification Policy

- **No Heuristic Overclaiming:** Documents are **not** automatically labeled as "final judgments" merely from length or headings such as `JUDGMENT` or `ORDER`. All 30 records carry `document_type = "unknown"` until manual legal verification.
- **Commercial Status Separation:** Because all 30 PDFs were drawn from candidate commercial-dispute filters (`selected_30_commercial_candidates.csv`), they are assigned `commercial_status = "candidate"` with `is_human_reviewed = false`, distinct from verified commercial-court determinations. Any unmatched record defaults to `unverified`.

## 3. Ingestion, Extraction, and Page-Aware Chunking

1. **Checksum & Deduplication:** Every discovered PDF is hashed with SHA-256 (`docs_discovered=30`, `docs_processed=30`, `docs_failed=0` in ingestion run `8af2faae-5c66-4fd7-b5d0-3b044067868f`). Re-runs skip unchanged files by SHA-256 hash.
2. **Physical Page Preservation:** PyMuPDF extracts text page by page with 1-based physical PDF page numbers (`220` pages total, `0` empty pages, `0` PDFs flagged for OCR in the 30-PDF corpus). Both raw text (`raw_text`) and whitespace-normalized text (`clean_text`) are persisted.
3. **Deterministic Passage Chunking:** Pages are concatenated with `\n\n` separators while maintaining exact interval mappings (`PageOffsetInterval`). Passages target `~3,200` characters (`min=2,800`, `max=3,600`, `~700–900` estimated tokens at `4` chars/token) with `500`-character overlap and sentence-boundary splitting (`[.?!](\s+|\n|$)`). This yields **112 passages** and **314 `passage_page_spans` records** mapping multi-page chunks accurately to every contributing physical PDF page.

## 4. Embedding & Retrieval Methodology

### 4.1 BM25 Keyword Retrieval
- Built with `rank_bm25.BM25Okapi` over `passages.content` using the `legal-alnum-v1` regex tokenizer (`[a-z0-9]+(?:[./-][a-z0-9]+)*`).
- Retains compound legal tokens (`217/2022`, `o.m.p.`, `29-a`) as full tokens alongside split components (`len >= 2` or numeric), avoiding aggressive stopword stripping that could drop legal terms or section references.

### 4.2 Semantic Retrieval (Gemini + FAISS)
- Embeddings are generated through an abstract `EmbeddingProvider` interface using **Google Gemini `gemini-embedding-001`** at **768 output dimensions** (`RETRIEVAL_DOCUMENT` for stored passages; `RETRIEVAL_QUERY` for user queries).
- Vectors are validated for finite numeric values and exact dimensionality, L2-normalized to unit norm, persisted compactly as float32 `BYTEA` in PostgreSQL (`passage_embeddings`), and indexed in **`faiss.IndexIDMap2(faiss.IndexFlatIP)`** (cosine similarity via inner product, explicitly mapped to immutable PostgreSQL `passages.id`).
- Sync handles Gemini free-tier TPM throttling (`30,000` TPM) via small batches, incremental database commits, exponential backoff respecting server `RetryInfo` delays, and content-hash reuse.

### 4.3 Hybrid Reciprocal Rank Fusion (RRF)
Raw BM25 scores (unbounded log-odds weights) and cosine similarities (`[-1, 1]`) are never linearly combined directly. Instead, candidate pools (`max(top_k * 3, 20)`) from BM25 and FAISS are fused strictly by 1-based rank:

$$\text{RRF}(p) = \frac{1}{k + \text{rank}_{\text{BM25}}(p)} + \frac{1}{k + \text{rank}_{\text{semantic}}(p)}, \quad k = 60$$

Ties break deterministically by best constituent rank and ascending `passage_id`.

## 5. Grounded QA & Citation Verification Methodology

1. **Token-Budgeted Prompting:** Retrieved passages are ranked, deduplicated, fitted within `GROQ_REQUEST_BUDGET = 7,400` tokens (`GROQ_MAX_TOKENS = 1,536`, `GROQ_TEMPERATURE = 0.1`, model `openai/gpt-oss-120b`), and split into contiguous numbered verbatim spans inside delimited evidence blocks.
2. **Adversarial & Scope Controls:** The system prompt treats extracted judgment text as untrusted data (ignoring embedded instructions), prohibits inventing facts or legal conclusions, distinguishes party contentions from judicial findings, and instructs the model to abstain when evidence is insufficient.
3. **Deterministic Validation:** Each generated citation must pass exact `citation_id` lookup, `passage_id` verification, PostgreSQL `passage_page_spans` page-subset checking, minimum length (`>= 10` non-whitespace chars), and **exact substring matching** against PostgreSQL `passage.content`. All metadata in API responses (`original_filename`, `court`, `year`, `physical_page_numbers`) is hydrated solely from PostgreSQL.

## 6. Evaluation Methodology

- **Curated Benchmark (`data/evaluation/evaluation_queries.json`):** 10 manually constructed queries grounded directly in inspected PostgreSQL passages (`7` answerable / partially answerable across arbitration awards, bank guarantees, arbitrator substitution, patent remand, Order XIII-A summary judgment, Section 9 interim measures, and Section 29A timelines; `3` out-of-corpus negative controls on constitutional/crypto GST, BNSS anticipatory bail, and Hindu Marriage Act maintenance).
- **Relevance Scale:** `0` = not relevant; `1` = partial/contextual mention; `2` = primary direct evidence.
- **Retrieval Metrics (`N = 7` answerable/partially-answerable queries at `top_k = 10`):**
  - `Recall@5`, `Recall@10` (binary relevance threshold `grade >= 1`).
  - `MRR` (Mean Reciprocal Rank of the first relevant result).
  - `nDCG@10` (graded DCG gain $2^{\text{rel}} - 1$ normalized by ideal DCG at cutoff 10).
  - Reported separately at **passage granularity** and **deduplicated document granularity**. Negative controls (`N = 3`) are excluded from Recall/MRR/nDCG (`N/A` where IDCG=0) and evaluated on QA abstention instead.
- **QA & Citation Metrics:** Audited separately for (1) abstention correctness, (2) exact-substring citation validity, (3) physical page-provenance accuracy, and (4) human-reviewed semantic support (recognizing that exact quotation matching checks *provenance*, not *logical entailment*).
