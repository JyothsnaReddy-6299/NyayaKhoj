"""Focused regression tests for Phase 3.3 precedent manifest loading, duplicate checks, and PDF resolution."""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from app.db.models.enums import CommercialStatus, ProcessingStatus
from app.ingestion.manifest_loader import discover_precedent_pdfs
from app.ingestion.pipeline import IngestionPipeline
from app.services.pdf_highlighter import DocumentPathSecurityError, resolve_safe_document_path


def _write_pdf(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), text, fontsize=11)
    doc.save(path)
    doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_manifest_fixture(
    root: Path,
    *,
    local_filename: str = "SC_2019_2019_15_295_317_EN.pdf",
    source_dataset: str = "indian-supreme-court-judgments",
    s3_uri: str = "s3://indian-supreme-court-judgments/data/pdf/year=2019/english/2019_15_295_317_EN.pdf",
    sha_override: str | None = None,
) -> Path:
    pdf_dir = root / "precedent_expansion" / "judgments" / (
        "supreme_court" if source_dataset == "indian-supreme-court-judgments" else "high_courts"
    )
    pdf_path = pdf_dir / local_filename
    actual_sha = _write_pdf(
        pdf_path,
        "Supreme Court judgment\nM/S Dyna Technologies Pvt Ltd v. M/S Crompton Greaves Ltd",
    )

    manifest_path = root / "precedent_expansion" / "manifests" / "precedent_download_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Local filename",
                "Source dataset",
                "Original source object path",
                "Court",
                "Case title",
                "Case number",
                "Decision date",
                "Citation",
                "Matched original citation",
                "Match confidence",
                "Download status",
                "File size",
                "SHA-256 hash",
                "Page count",
                "Validation note",
                "Citation occurrences",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "Local filename": local_filename,
                "Source dataset": source_dataset,
                "Original source object path": s3_uri,
                "Court": "Supreme Court of India",
                "Case title": "M/S. DYNA TECHNOLOGIES PVT. LTD. versus M/S. CROMPTON GREAVES LTD.",
                "Case number": "2019 INSC 1395",
                "Decision date": "18-12-2019",
                "Citation": "[2019] 15 S.C.R. 295",
                "Matched original citation": "(2019) 20 SCC 1",
                "Match confidence": "strong",
                "Download status": "downloaded",
                "File size": str(pdf_path.stat().st_size),
                "SHA-256 hash": sha_override or actual_sha,
                "Page count": "1",
                "Validation note": "Validated",
                "Citation occurrences": "8",
            }
        )

    official_json = manifest_path.with_name("precedent_official_metadata.json")
    official_json.write_text(
        json.dumps(
            {
                local_filename: {
                    "metadata_source_file": "Dataset/precedent_expansion/metadata/supreme_court/year=2019/metadata.parquet",
                    "cnr": "ESCR010003562019",
                    "title": "M/S. DYNA TECHNOLOGIES PVT. LTD. versus M/S. CROMPTON GREAVES LTD.",
                    "petitioner": "M/S. DYNA TECHNOLOGIES PVT. LTD.",
                    "respondent": "M/S. CROMPTON GREAVES LTD.",
                    "judge": "N.V. RAMANA, AJAY RASTOGI",
                    "citation": "[2019] 15 S.C.R. 295",
                    "case_id": "2019 INSC 1395",
                    "decision_date": "18-12-2019",
                    "disposal_nature": "Disposed off",
                    "court": "Supreme Court of India",
                    "parquet_year": "2019",
                }
            }
        ),
        encoding="utf-8",
    )
    return pdf_path


def test_discover_precedent_pdfs_maps_official_metadata_and_preserves_defaults(tmp_path: Path) -> None:
    pdf_path = _create_manifest_fixture(tmp_path)
    items = discover_precedent_pdfs(tmp_path)
    assert len(items) == 1
    item = items[0]
    assert item.file_path == pdf_path.resolve()
    assert item.relative_path == "precedent_expansion/judgments/supreme_court/SC_2019_2019_15_295_317_EN.pdf"
    assert item.original_filename == "2019_15_295_317_EN.pdf"
    assert item.cnr == "ESCR010003562019"
    assert item.year == 2019
    assert item.parquet_decision_date == date(2019, 12, 18)
    assert item.commercial_status == CommercialStatus.UNVERIFIED
    assert item.metadata_seed is not None
    assert item.metadata_seed["petitioners"] == ["M/S. DYNA TECHNOLOGIES PVT. LTD."]
    assert item.metadata_seed["respondents"] == ["M/S. CROMPTON GREAVES LTD."]
    assert item.metadata_seed["field_provenance_json"]["neutral_citation"] == "2019 INSC 1395"
    assert item.metadata_seed["field_provenance_json"]["reporter_citation"] == "[2019] 15 S.C.R. 295"

    # Also verify PDF containment helper accepts the nested expansion relative path and blocks traversal
    resolved = resolve_safe_document_path(tmp_path, item.relative_path)
    assert resolved == pdf_path.resolve()
    with pytest.raises(DocumentPathSecurityError):
        resolve_safe_document_path(tmp_path, "../outside.pdf")


def test_discover_precedent_pdfs_rejects_sha256_mismatch(tmp_path: Path) -> None:
    _create_manifest_fixture(tmp_path, sha_override="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        discover_precedent_pdfs(tmp_path, verify_sha256=True)


def test_inspect_duplicates_detects_exact_and_ambiguous_candidates(tmp_path: Path, monkeypatch) -> None:
    pdf_path = _create_manifest_fixture(tmp_path)
    items = discover_precedent_pdfs(tmp_path)
    actual_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    class _DummySession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # Case 1: exact SHA-256 duplicate
    existing_doc = SimpleNamespace(
        id=uuid.uuid4(),
        local_filename="SC_2019_2019_15_295_317_EN.pdf",
        sha256_hash=actual_sha,
        processing_status=ProcessingStatus.CHUNKED,
        case_number="2019 INSC 1395",
        case_title="M/S. DYNA TECHNOLOGIES PVT. LTD. versus M/S. CROMPTON GREAVES LTD.",
        parquet_decision_date=date(2019, 12, 18),
    )

    class _FakeRepoDup:
        def __init__(self, _s):
            pass

        def get_by_sha256(self, h):
            return existing_doc if h == actual_sha else None

        def get_by_relative_path(self, _p):
            return None

        def get_by_s3_uri(self, _u):
            return None

        def list_by_cnr(self, _c):
            return []

        def get_by_case_identity(self, **_kw):
            return None

        def list_by_court_and_year(self, **_kw):
            return []

    monkeypatch.setattr("app.ingestion.pipeline.DocumentRepository", _FakeRepoDup)
    pipeline = IngestionPipeline(lambda: _DummySession(), dataset_root=tmp_path)
    dup_report = pipeline.inspect_duplicates(items)
    assert dup_report["existing_duplicates_count"] == 1
    assert dup_report["new_records_count"] == 0
    assert dup_report["existing_duplicates"][0]["reason"] == "sha256_match"

    # Case 2: same title+court+year but different SHA-256 and decision date -> ambiguous candidate, NOT skipped as exact duplicate
    other_order = SimpleNamespace(
        id=uuid.uuid4(),
        local_filename="SC_2019_review_order.pdf",
        case_number="2019 INSC 9999",
        case_title="M/S. DYNA TECHNOLOGIES PVT. LTD. versus M/S. CROMPTON GREAVES LTD.",
        parquet_decision_date=date(2019, 5, 1),
    )

    class _FakeRepoAmbig:
        def __init__(self, _s):
            pass

        def get_by_sha256(self, _h):
            return None

        def get_by_relative_path(self, _p):
            return None

        def get_by_s3_uri(self, _u):
            return None

        def list_by_cnr(self, _c):
            return []

        def get_by_case_identity(self, **_kw):
            return None

        def list_by_court_and_year(self, **_kw):
            return [other_order]

    monkeypatch.setattr("app.ingestion.pipeline.DocumentRepository", _FakeRepoAmbig)
    ambig_report = pipeline.inspect_duplicates(items)
    assert ambig_report["existing_duplicates_count"] == 0
    assert ambig_report["new_records_count"] == 1
    assert ambig_report["ambiguous_candidates_count"] == 1


def test_run_discovered_ingests_new_document_and_is_idempotent_on_rerun(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _create_manifest_fixture(tmp_path)
    items = discover_precedent_pdfs(tmp_path)

    state: dict[str, object] = {
        "docs": {},
        "pages": [],
        "passages": [],
        "spans": [],
        "metas": {},
        "runs": {},
    }

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def commit(self):
            return None

    class _RunRepo:
        def __init__(self, _s):
            pass

        def create_run(self, **kw):
            run = SimpleNamespace(id=uuid.uuid4(), **kw)
            state["runs"][run.id] = run  # type: ignore[index]
            return run

        def finish_run(self, run_id, **kw):
            return state["runs"][run_id]  # type: ignore[index]

    class _DocRepo:
        def __init__(self, _s):
            pass

        def get_by_sha256(self, h):
            return next((d for d in state["docs"].values() if d.sha256_hash == h), None)  # type: ignore[union-attr]

        def get_by_relative_path(self, p):
            return next((d for d in state["docs"].values() if d.relative_path == p), None)  # type: ignore[union-attr]

        def get_by_s3_uri(self, u):
            return next((d for d in state["docs"].values() if d.s3_uri == u), None)  # type: ignore[union-attr]

        def list_by_cnr(self, c):
            return [d for d in state["docs"].values() if d.cnr == c]  # type: ignore[union-attr]

        def get_by_case_identity(self, *, case_number, court_name, decision_date):
            return None

        def create_document(self, **kw):
            doc = SimpleNamespace(id=uuid.uuid4(), **kw)
            state["docs"][doc.id] = doc  # type: ignore[index]
            return doc

        def update_processing_status(self, doc_id, **kw):
            doc = state["docs"][doc_id]  # type: ignore[index]
            for k, v in kw.items():
                if k != "clear_error":
                    setattr(doc, k, v)
            return doc

    class _MetaRepo:
        def __init__(self, _s):
            pass

        def get_current_for_document(self, doc_id):
            return state["metas"].get(doc_id)  # type: ignore[union-attr]

        def add_new_version(self, **kw):
            state["metas"][kw["document_id"]] = kw  # type: ignore[index]
            return kw

    class _PageRepo:
        def __init__(self, _s):
            pass

        def bulk_create_pages(self, doc_id, page_dicts):
            rows = []
            for d in page_dicts:
                row = SimpleNamespace(id=uuid.uuid4(), document_id=doc_id, **d)
                state["pages"].append(row)  # type: ignore[union-attr]
                rows.append(row)
            return rows

    class _PassageRepo:
        def __init__(self, _s):
            pass

        def create_passage_with_spans(self, **kw):
            p = SimpleNamespace(id=len(state["passages"]) + 1, **kw)  # type: ignore[arg-type]
            state["passages"].append(p)  # type: ignore[union-attr]
            state["spans"].extend(kw["spans"])  # type: ignore[union-attr]
            return p

    monkeypatch.setattr("app.ingestion.pipeline.IngestionRunRepository", _RunRepo)
    monkeypatch.setattr("app.ingestion.pipeline.DocumentRepository", _DocRepo)
    monkeypatch.setattr("app.ingestion.pipeline.DocumentMetadataRepository", _MetaRepo)
    monkeypatch.setattr("app.ingestion.pipeline.DocumentPageRepository", _PageRepo)
    monkeypatch.setattr("app.ingestion.pipeline.PassageRepository", _PassageRepo)

    pipeline = IngestionPipeline(lambda: _Session(), dataset_root=tmp_path)
    first_run = pipeline.run_discovered(items, source_manifest="precedent_download_manifest.csv")
    assert first_run.docs_processed == 1
    assert first_run.docs_skipped == 0
    assert first_run.total_pages_extracted == 1
    assert first_run.total_passages_generated == 1
    assert first_run.total_page_spans_generated == 1
    created_doc = next(iter(state["docs"].values()))  # type: ignore[union-attr]
    original_uuid = created_doc.id
    assert created_doc.processing_status == ProcessingStatus.CHUNKED

    second_run = pipeline.run_discovered(items, source_manifest="precedent_download_manifest.csv")
    assert second_run.docs_processed == 0
    assert second_run.docs_skipped == 1
    assert next(iter(state["docs"].values())).id == original_uuid  # type: ignore[union-attr]
    assert len(state["passages"]) == 1  # type: ignore[arg-type]
