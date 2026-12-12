# NyayaKhoj Evaluation Report

This report documents the reproducible retrieval and grounded QA evaluation conducted on the ingested 30-PDF (`220` pages, `112` passages) NyayaKhoj corpus using `backend/cli/run_evaluation.py`.

## 1. Benchmark Dataset (`nyayakhoj_eval_v1`)

All queries and relevance judgments in `data/evaluation/evaluation_queries.json` were constructed directly from manually inspected PostgreSQL passages and physical PDF page spans (`Dataset/` and indexes remained untouched):

| Category | Count | Topics Covered |
| --- | ---: | --- |
| **Answerable** | 6 | Section 34 award challenges (`Q01`), Bank guarantee encashment / s.17 (`Q02`), Section 11(6) substitution / *Perkins* recusal (`Q03`), Patent Controller unreasoned remand (`Q04`), Order XIII-A summary judgment (`Q05`), Section 9 railway PVC payment dispute (`Q06`) |
| **Partially Answerable** | 1 | Section 29A arbitral mandate timelines & extension orders (`Q07`) |
| **Unanswerable (Negative Controls)** | 3 | *Kesavananda Bharati* Basic Structure & crypto GST (`Q08`), BNSS Section 482 anticipatory bail (`Q09`), Hindu Marriage Act s.24 maintenance (`Q10`) |
| **Total** | **10** | — |

### Relevance Scale
- `2`: Highly relevant / primary direct evidence addressing the query.
- `1`: Partially relevant / secondary or contextual discussion.
- `0`: Not relevant to the query.

Binary threshold for `Recall@k` and `MRR` is `grade >= 1`. Graded gain for `nDCG@10` is $2^{\text{grade}} - 1$. Retrieval metrics are computed over the `N = 7` queries with non-empty ground-truth relevance sets (`Q01`–`Q07`); out-of-corpus negative controls (`Q08`–`Q10`, `IDCG = 0`) are marked `N/A` in `data/evaluation/retrieval_results.csv` and evaluated on QA abstention instead.

## 2. Retrieval Evaluation Results (`top_k = 10`, `N = 7` Queries)

All 30 search runs (`10` queries × `3` modes) completed with `0` errors.

### 2.1 Passage-Level Metrics

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BM25** (`rank-bm25`, `legal-alnum-v1`) | 0.5765 | 0.8070 | **0.9286** | 0.8201 | **70.27** |
| **Semantic** (`gemini-embedding-001` + FAISS) | 0.7007 | 0.8155 | 0.9048 | 0.8248 | 1396.70 |
| **Hybrid RRF** (`k = 60`) | **0.7364** | **0.8690** | 0.9048 | **0.8337** | 1353.25 |

### 2.2 Document-Level Metrics (Deduplicated by First-Seen Passage Rank)

| Mode | Doc Recall@5 | Doc Recall@10 | Doc MRR | Doc nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| **BM25** | 0.8714 | 0.9000 | **1.0000** | 0.9462 |
| **Semantic** | 0.9238 | **0.9524** | **1.0000** | 0.9501 |
| **Hybrid RRF** (`k = 60`) | **0.9286** | 0.9286 | **1.0000** | **0.9707** |

### 2.3 Key Retrieval Findings
- **Hybrid RRF Gains on Passage Recall & Graded Ranking:** RRF improved passage `Recall@5` (`+0.1599` over BM25, `+0.0357` over semantic) and passage `Recall@10` (`+0.0620` over BM25, `+0.0535` over semantic), while achieving the strongest graded ranking (`passage nDCG@10 = 0.8337`, `doc nDCG@10 = 0.9707`).
- **Exact Legal Terms vs. Conceptual Paraphrase:** BM25 led slightly on passage `MRR` (`0.9286` vs `0.9048`) because exact party/issue keywords in `Q02` (*Ramky*, *MBGs*) ranked `P=2` at position 2 under BM25 vs. position 3 under semantic/hybrid. Conversely, semantic search substantially outperformed BM25 on `Q05` (`P=36` missed by BM25, caught at rank 2 by semantic), `Q03` (surfacing secondary *Perkins* order `P=85`), and `Q07` (catching all `5` Section 29A documents vs `4` under BM25).
- **Latency:** BM25 first-query index load took `514.34 ms` and averaged `~20.9 ms` across subsequent queries (`70.27 ms` overall mean). Semantic (`1396.70 ms` mean) and hybrid (`1353.25 ms` mean) modes reflect live Gemini query-embedding API latency.

## 3. Grounded QA, Citation Verification, and Abstention Results

Eight QA cases (`QA01`–`QA08`) stored in `data/evaluation/qa_results.csv` combine verified PostgreSQL audit turns (`qa_turns` + `qa_citations`) with manual judgment annotations in `data/evaluation/qa_manual_judgments.json`.

| Eval ID | Query | Mode (`top_k`) | Status | Abstained (Expected) | Verified Citations | Exact Substring & Page Provenance | Semantic Support |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `QA01` | `Q01` (Sec. 34 grounds) | `hybrid` (`3`) | `success` | `False` (`False`) | 1 (`P47:[7]`) | `True` / `True` | Citation: `yes`; Answer: audit-only (prose not stored in DB) |
| `QA02` | `Q01` (Sec. 34 grounds) | `hybrid` (`5`) | `success` | `False` (`False`) | 7 (`P47,P31,P27,P28`) | `True` / `True` | Citation: `yes` (2 non-exact claims stripped); Answer: audit-only |
| `QA03` | `Q01` (bias/delay/deductions) | `bm25` (`5`) | `success` | `False` (`False`) | 1 (`P44:[2,3,4]`) | `True` / `True` | Citation: `yes`; Answer: audit-only |
| `QA04` | `Q04` (Panasonic patent remand) | `hybrid` (`3`) | `llm_error` | `True` (`False`, N/A) | 0 | `N/A` / `N/A` | Groq HTTP 400 (`max completion tokens reached before generating a valid document`) |
| `QA05` | `Q05` (Sandvik Order XIII-A) | `hybrid` (`3`) | `success` | `False` (`False`) | 1 (`P35:[1,2,3,4]`) | `True` / `True` | **Live prose observed:** `yes` (`Order XIII-A Rules 3, 6(1)(a) r/w Order VIII Rule 10 CPC`) |
| `QA06` | `Q08` (*Kesavananda* / crypto GST) | `hybrid` (`3`) | `abstained` | `True` (`True`) | 0 | `N/A` | Correct abstention on out-of-corpus query |
| `QA07` | `Q08` (*Kesavananda* / crypto GST) | `bm25` (`5`) | `abstained` | `True` (`True`) | 0 | `N/A` | Correct abstention under BM25 |
| `QA08` | `Q09` (BNSS s.482 bail) | `hybrid` (`3`) | `abstained` | `True` (`True`) | 0 | `N/A` | Correct abstention on out-of-corpus query |

### 3.1 Verification vs. Faithfulness Distinction
- **Exact Substring & Page Provenance (`10/10` citations = 100%):** Every persisted citation in PostgreSQL passed automated re-verification confirming that `supporting_excerpt` is a verbatim substring of `passages.content` and all `physical_page_numbers` match `passage_page_spans` (`1`–`7`).
- **Abstention Accuracy (`3/3` negative controls = 100%):** Both *Kesavananda Bharati*/crypto and BNSS criminal bail queries abstained cleanly with `0` citations despite returning lexical/vector top passages from the arbitration corpus.
- **Operational Failure Mode (`QA04`):** Retrieval succeeded (`[87, 88, 86]`), yet Groq strict JSON mode on `openai/gpt-oss-120b` failed twice with `HTTP 400` because internal reasoning tokens consumed the `1,536`-token completion budget before closing valid JSON. This illustrates the sensitivity of reasoning-enabled structured JSON outputs to `max_tokens` limits under strict free-tier TPM constraints (`8,000` TPM).
- **Semantic Support:** Exact substring checks verify source provenance, not full logical entailment. Only live-observed response `QA05` allowed end-to-end semantic inspection of the full answer prose alongside its verified citation; `QA01`–`QA03` rely on `qa_turns`/`qa_citations` audit logs where verified excerpts match the queried issues.

## 4. Reproducing Evaluation

```powershell
# Re-run full retrieval + QA audit without triggering new Groq calls:
backend\.venv\Scripts\python.exe backend\cli\run_evaluation.py

# Refresh QA CSV from PostgreSQL logs without calling Gemini embeddings:
backend\.venv\Scripts\python.exe backend\cli\run_evaluation.py --skip-retrieval
```
