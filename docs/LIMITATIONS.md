# NyayaKhoj Known Limitations

NyayaKhoj is a research prototype developed as a B.Tech final-year project. It is **not** a substitute for qualified legal advice or comprehensive commercial legal research databases. The following technical and corpus limitations apply directly to the current system:

## 1. Small, Unbalanced Corpus (30 PDFs)
- The indexed corpus contains only **30 selected PDFs** (`220` physical pages, `112` passages) out of `1,718,745` metadata rows in the underlying Parquet files.
- Coverage is restricted to **High Court of Delhi (`18` documents)** and **Madras High Court (`12` documents)** from **2024–2025** (`0` Madurai Bench documents and `0` Supreme Court / other High Court decisions in the indexed PDFs).
- Retrieval results and QA answers therefore reflect only these 30 documents and cannot be extrapolated as representative of Indian commercial jurisprudence generally.

## 2. Procedural Orders & Unverified Document Classifications
- Several documents in the 30-PDF sample are short procedural, interim, cost-computation, or mandate-extension orders (`ARB.P.`, `O.M.P.(MISC.)(COMM.)`, Section 9/11/29A petitions, I.A. orders) rather than comprehensive final merits judgments.
- All 30 documents retain conservative system labels (`document_type = "unknown"`, `commercial_status = "candidate"`, `is_human_reviewed = false`). Additionally, the `disposal_nature` column in the source Delhi metadata CSV is blank for all 18 Delhi records.

## 3. Approximate Character-Based Chunking
- Chunk boundaries use a deterministic character-count approximation (`1` token `~=` `4` characters; target `2,800–3,600` characters, `500`-character overlap) rather than a subword model tokenizer or legal-section structural parser (e.g., issue/holding segmentation).
- Long factual paragraphs or tables can straddle chunk boundaries despite sentence-end heuristics and multi-page span tracking.

## 4. No OCR Pipeline for Scanned PDFs
- Text extraction relies strictly on PyMuPDF's embedded text layer. While the ingestion pipeline flags low/no-text PDFs with `needs_ocr = True` (`0` flagged in the current 30 text-borne PDFs), scanned image-only court PDFs cannot be extracted or searched until an OCR stage is added.

## 5. External API Rate Limits and Token Budgets
- **Gemini Free Tier (`30,000` TPM):** Bulk embedding sync requires small batch sizes, inter-batch delays, and exponential backoff with server `RetryInfo` handling.
- **Groq On-Demand Tier (`8,000` TPM for `openai/gpt-oss-120b`):** Grounded QA must fit system instructions, numbered verbatim evidence, and completion reservation (`GROQ_MAX_TOKENS = 1,536`) within a `7,400`-token request budget, constraining default retrieval depth to `top_k = 3` (with explicit truncation at `top_k = 5` on long passages). Exceeding the token budget or request cadence can trigger HTTP 413/429 errors.

## 6. Incomplete LLM Reasoning & Strict Verifier Tradeoffs
- Generated answers reflect only the top-`k` passages fitted into the prompt and may omit caveats appearing on unretrieved pages of long orders (such as the 83-page Madras order in the corpus).
- Requiring **exact verbatim substring matches** for every `supporting_excerpt` eliminates hallucinated quotes and broken offsets, but if the LLM normalizes a PDF line break or paraphrase inside `supporting_excerpt`, deterministic validation rejects that citation and may trigger conservative abstention (`validation_abstained`).

## 7. Exact Quotation Validity != Semantic Entailment
- Passing deterministic citation verification proves that a quoted snippet physically exists in a specific PostgreSQL passage and physical PDF page range—it does **not** automatically guarantee that the model's surrounding prose logically entails or accurately interprets that passage. Manual semantic review remains necessary to audit answer faithfulness.

## 8. Small, Manually Curated Evaluation Sample
- The benchmark in `data/evaluation/evaluation_queries.json` consists of **10 manually curated queries** (`7` answerable/partially answerable for retrieval metrics, `3` out-of-corpus negative controls for abstention). While every ground-truth passage and document label was manually verified against PostgreSQL records, statistical variance on a 10-query sample is high, and relevance judgments over the 83-page Madras order could miss minor peripheral mentions outside inspected keyword searches.
