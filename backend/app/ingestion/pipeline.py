"""Idempotent ingestion pipeline orchestrating discovery, extraction, chunking, and persistence."""

import hashlib
import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf
from sqlalchemy.orm import Session, sessionmaker

from app.db.models.enums import (
    DocumentType,
    ExtractionMethod,
    IngestionRunStatus,
    IngestionRunType,
    ProcessingStatus,
)
from app.db.repositories import (
    DocumentMetadataRepository,
    DocumentPageRepository,
    DocumentRepository,
    IngestionRunRepository,
    PassageRepository,
)
from app.ingestion.chunker import chunk_document_pages
from app.ingestion.manifest_loader import DiscoveredPdf, discover_selected_pdfs
from app.ingestion.metadata_service import enrich_document_in_session
from app.ingestion.pdf_extractor import extract_pdf_pages

logger = logging.getLogger(__name__)

PARSER_VERSION = "pymupdf-2.2"
CHUNKER_VERSION = "char-approx-800tok-v1"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class IngestionSummary:
    """Aggregate report produced by an ingestion run."""

    run_id: str
    status: str
    docs_discovered: int
    docs_processed: int
    docs_skipped: int
    docs_failed: int
    total_pages_extracted: int
    total_empty_pages: int
    total_failed_pages: int
    total_passages_generated: int
    total_page_spans_generated: int
    pdfs_flagged_for_ocr: list[str]
    failures: list[dict[str, str]]


def _normalize_title_key(title: str | None) -> str | None:
    if not title:
        return None
    stripped = re.sub(r"^[A-Za-z0-9./()\-\s]+?\bof\s+", "", title.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()
    return cleaned or None


def _find_existing_document(
    doc_repo: DocumentRepository,
    item: DiscoveredPdf,
    sha256_hash: str,
) -> tuple[Any | None, str | None]:
    """Match an incoming PDF to an existing document using canonical identity checks."""
    matched = doc_repo.get_by_sha256(sha256_hash)
    if matched is not None:
        return matched, "sha256_match"
    matched = doc_repo.get_by_relative_path(item.relative_path)
    if matched is not None:
        return matched, "relative_path_match"
    if item.s3_uri:
        matched = doc_repo.get_by_s3_uri(item.s3_uri)
        if matched is not None:
            return matched, "s3_uri_match"
    if item.cnr:
        cnr_hits = [
            d for d in doc_repo.list_by_cnr(item.cnr)
            if d.original_filename == item.original_filename
        ]
        if cnr_hits:
            return cnr_hits[0], "cnr_filename_match"
    if item.case_number and item.court_name and item.parquet_decision_date is not None:
        matched = doc_repo.get_by_case_identity(
            case_number=item.case_number,
            court_name=item.court_name,
            decision_date=item.parquet_decision_date,
        )
        if matched is not None:
            return matched, "case_number_court_date_match"
    return None, None


class IngestionPipeline:
    """Runs idempotent PDF ingestion into PostgreSQL using per-document transactions."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        dataset_root: Path,
        report_dir: Path | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._dataset_root = dataset_root.resolve()
        self._report_dir = report_dir

    def inspect_duplicates(self, discovered: list[DiscoveredPdf]) -> dict[str, Any]:
        """Run read-only manifest, PDF readability, and 4-tier duplicate checks against PostgreSQL."""
        new_records: list[dict[str, Any]] = []
        existing_duplicates: list[dict[str, Any]] = []
        ambiguous_candidates: list[dict[str, Any]] = []
        unreadable_pdfs: list[dict[str, Any]] = []

        with self._session_factory() as session:
            doc_repo = DocumentRepository(session)
            for item in discovered:
                sha256_hash = compute_sha256(item.file_path)
                file_size_bytes = item.file_path.stat().st_size

                try:
                    with pymupdf.open(item.file_path) as pdf_doc:
                        pdf_pages = pdf_doc.page_count
                        if pdf_pages <= 0:
                            unreadable_pdfs.append(
                                {"local_filename": item.local_filename, "error": "Zero pages"}
                            )
                except Exception as exc:
                    unreadable_pdfs.append(
                        {"local_filename": item.local_filename, "error": f"{type(exc).__name__}: {exc}"}
                    )
                    pdf_pages = 0

                matched_doc, dup_reason = _find_existing_document(doc_repo, item, sha256_hash)

                if matched_doc is not None:
                    existing_duplicates.append(
                        {
                            "local_filename": item.local_filename,
                            "existing_document_id": str(matched_doc.id),
                            "existing_local_filename": matched_doc.local_filename,
                            "reason": dup_reason,
                        }
                    )
                    continue

                # Check canonical title+court+year ambiguity without silent deduplication
                item_title_key = _normalize_title_key(item.case_title)
                if item_title_key and item.court_name and item.year is not None:
                    same_cy = doc_repo.list_by_court_and_year(
                        court_name=item.court_name,
                        year=item.year,
                    )
                    similar = [
                        d
                        for d in same_cy
                        if _normalize_title_key(d.case_title) == item_title_key
                    ]
                    if similar:
                        ambiguous_candidates.append(
                            {
                                "local_filename": item.local_filename,
                                "case_number": item.case_number,
                                "decision_date": str(item.parquet_decision_date or ""),
                                "similar_existing": [
                                    {
                                        "document_id": str(d.id),
                                        "local_filename": d.local_filename,
                                        "case_number": d.case_number,
                                        "decision_date": str(d.parquet_decision_date or ""),
                                    }
                                    for d in similar
                                ],
                            }
                        )

                new_records.append(
                    {
                        "local_filename": item.local_filename,
                        "original_filename": item.original_filename,
                        "relative_path": item.relative_path,
                        "court_name": item.court_name,
                        "year": item.year,
                        "case_number": item.case_number,
                        "page_count": pdf_pages,
                        "file_size_bytes": file_size_bytes,
                        "sha256_hash": sha256_hash,
                    }
                )

        return {
            "total_discovered": len(discovered),
            "new_records_count": len(new_records),
            "existing_duplicates_count": len(existing_duplicates),
            "ambiguous_candidates_count": len(ambiguous_candidates),
            "unreadable_pdfs_count": len(unreadable_pdfs),
            "new_records": new_records,
            "existing_duplicates": existing_duplicates,
            "ambiguous_candidates": ambiguous_candidates,
            "unreadable_pdfs": unreadable_pdfs,
        }

    def run(
        self,
        *,
        pdf_subdir: Path = Path("judgments") / "selected_2024_2025",
        candidate_csv_relpath: Path = Path("selected_30_commercial_candidates.csv"),
        reparse: bool = False,
    ) -> IngestionSummary:
        """Discover and ingest PDFs cleanly, skipping unchanged SHA-256 documents."""
        discovered = discover_selected_pdfs(
            self._dataset_root,
            pdf_subdir=pdf_subdir,
            candidate_csv_relpath=candidate_csv_relpath,
        )
        return self.run_discovered(
            discovered,
            source_manifest=candidate_csv_relpath.as_posix(),
            reparse=reparse,
        )

    def run_discovered(
        self,
        discovered: list[DiscoveredPdf],
        *,
        source_manifest: str,
        reparse: bool = False,
    ) -> IngestionSummary:
        """Ingest a pre-discovered list of PDFs idempotently into PostgreSQL."""
        run_type = IngestionRunType.REPARSE if reparse else IngestionRunType.INCREMENTAL

        # 1. Create IngestionRun record
        with self._session_factory() as session:
            run_repo = IngestionRunRepository(session)
            run = run_repo.create_run(
                run_type=run_type,
                source_manifest=source_manifest,
                parser_version=PARSER_VERSION,
                chunker_version=CHUNKER_VERSION,
            )
            run_id = run.id
            session.commit()

        docs_processed = 0
        docs_skipped = 0
        docs_failed = 0
        total_pages_extracted = 0
        total_empty_pages = 0
        total_failed_pages = 0
        total_passages_generated = 0
        total_page_spans_generated = 0
        pdfs_flagged_for_ocr: list[str] = []
        failures: list[dict[str, str]] = []

        # 2. Process each PDF in an isolated transaction so one failure never blocks others
        for item in discovered:
            try:
                outcome = self._process_single_pdf(item, run_id=run_id, reparse=reparse)
                if outcome["action"] == "skipped":
                    docs_skipped += 1
                    if outcome["needs_ocr"]:
                        pdfs_flagged_for_ocr.append(item.local_filename)
                else:
                    docs_processed += 1
                    total_pages_extracted += outcome["pages_extracted"]
                    total_empty_pages += outcome["empty_pages"]
                    total_failed_pages += outcome["failed_pages"]
                    total_passages_generated += outcome["passages_generated"]
                    total_page_spans_generated += outcome["page_spans_generated"]
                    if outcome["needs_ocr"]:
                        pdfs_flagged_for_ocr.append(item.local_filename)
            except Exception as exc:
                docs_failed += 1
                error_msg = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed ingesting PDF %s", item.local_filename)
                failures.append(
                    {
                        "local_filename": item.local_filename,
                        "relative_path": item.relative_path,
                        "error": error_msg,
                    }
                )
                self._record_document_failure(item, run_id=run_id, error_msg=error_msg)

        # 3. Finalize IngestionRun
        if docs_failed == 0:
            final_status = IngestionRunStatus.COMPLETED
        elif docs_processed > 0 or docs_skipped > 0:
            final_status = IngestionRunStatus.PARTIAL_FAILED
        else:
            final_status = IngestionRunStatus.FAILED

        error_summary: dict[str, Any] | None = {"failures": failures} if failures else None

        with self._session_factory() as session:
            run_repo = IngestionRunRepository(session)
            run_repo.finish_run(
                run_id,
                status=final_status,
                docs_discovered=len(discovered),
                docs_processed=docs_processed,
                docs_skipped=docs_skipped,
                docs_failed=docs_failed,
                error_summary=error_summary,
            )
            session.commit()

        summary = IngestionSummary(
            run_id=str(run_id),
            status=final_status.value,
            docs_discovered=len(discovered),
            docs_processed=docs_processed,
            docs_skipped=docs_skipped,
            docs_failed=docs_failed,
            total_pages_extracted=total_pages_extracted,
            total_empty_pages=total_empty_pages,
            total_failed_pages=total_failed_pages,
            total_passages_generated=total_passages_generated,
            total_page_spans_generated=total_page_spans_generated,
            pdfs_flagged_for_ocr=pdfs_flagged_for_ocr,
            failures=failures,
        )

        if self._report_dir is not None:
            self._write_report(summary)

        return summary

    def _process_single_pdf(
        self,
        item: DiscoveredPdf,
        *,
        run_id: uuid.UUID,
        reparse: bool,
    ) -> dict[str, Any]:
        file_size_bytes = item.file_path.stat().st_size
        sha256_hash = compute_sha256(item.file_path)

        with self._session_factory() as session:
            doc_repo = DocumentRepository(session)
            meta_repo = DocumentMetadataRepository(session)
            page_repo = DocumentPageRepository(session)
            passage_repo = PassageRepository(session)

            existing, _ = _find_existing_document(doc_repo, item, sha256_hash)

            if (
                existing is not None
                and not reparse
                and existing.processing_status == ProcessingStatus.CHUNKED
            ):
                return {"action": "skipped", "needs_ocr": existing.needs_ocr}

            # Extract pages first so a corrupt PDF fails before mutating existing pages
            extracted = extract_pdf_pages(item.file_path)

            if existing is None:
                document = doc_repo.create_document(
                    cnr=item.cnr,
                    original_filename=item.original_filename,
                    local_filename=item.local_filename,
                    relative_path=item.relative_path,
                    s3_uri=item.s3_uri,
                    sha256_hash=sha256_hash,
                    file_size_bytes=file_size_bytes,
                    page_count=extracted.page_count,
                    court_name=item.court_name,
                    aws_court_code=item.aws_court_code,
                    aws_bench=item.aws_bench,
                    bench_label=item.bench_label,
                    year=item.year,
                    case_title=item.case_title,
                    case_type=item.case_type,
                    case_number=item.case_number,
                    parquet_decision_date=item.parquet_decision_date,
                    filename_date=item.filename_date,
                    disposal_nature=item.disposal_nature,
                    document_type=DocumentType.UNKNOWN,
                    document_type_basis=(
                        "Conservative ingestion default; not auto-classified from keywords or length."
                    ),
                    commercial_status=item.commercial_status,
                    is_human_reviewed=False,
                    processing_status=ProcessingStatus.PENDING,
                    needs_ocr=extracted.needs_ocr,
                    latest_ingestion_run_id=run_id,
                )
            else:
                document = existing
                # Clear prior passages and pages before re-inserting updated extraction
                passage_repo.delete_by_document(document.id)
                page_repo.delete_by_document(document.id)
                doc_repo.update_processing_status(
                    document.id,
                    processing_status=ProcessingStatus.PENDING,
                    page_count=extracted.page_count,
                    needs_ocr=extracted.needs_ocr,
                    clear_error=True,
                    sha256_hash=sha256_hash,
                    file_size_bytes=file_size_bytes,
                    latest_ingestion_run_id=run_id,
                )

            if item.metadata_seed is not None and meta_repo.get_current_for_document(document.id) is None:
                meta_repo.add_new_version(
                    document_id=document.id,
                    extraction_method=ExtractionMethod.PARQUET_SEED,
                    ingestion_run_id=run_id,
                    field_provenance_json=item.metadata_seed["field_provenance_json"],
                    judges=item.metadata_seed.get("judges", []),
                    petitioners=item.metadata_seed.get("petitioners", []),
                    respondents=item.metadata_seed.get("respondents", []),
                    dispute_category=item.metadata_seed.get("dispute_category"),
                )

            page_rows = page_repo.bulk_create_pages(
                document.id,
                [
                    {
                        "page_number": p.page_number,
                        "raw_text": p.raw_text,
                        "clean_text": p.clean_text,
                        "page_char_count": p.page_char_count,
                        "extraction_status": p.extraction_status,
                    }
                    for p in extracted.pages
                ],
            )
            doc_repo.update_processing_status(
                document.id,
                processing_status=ProcessingStatus.EXTRACTED,
                latest_ingestion_run_id=run_id,
            )

            chunks = chunk_document_pages(page_rows)
            span_count = 0
            for chunk in chunks:
                passage_repo.create_passage_with_spans(
                    document_id=document.id,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    chunk_index=chunk.chunk_index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    spans=[
                        {
                            "document_page_id": s.document_page_id,
                            "passage_start_char": s.passage_start_char,
                            "passage_end_char": s.passage_end_char,
                            "page_start_char": s.page_start_char,
                            "page_end_char": s.page_end_char,
                        }
                        for s in chunk.page_spans
                    ],
                )
                span_count += len(chunk.page_spans)

            doc_repo.update_processing_status(
                document.id,
                processing_status=ProcessingStatus.CHUNKED,
                latest_ingestion_run_id=run_id,
            )
            if hasattr(doc_repo, "update_extracted_metadata"):
                enrich_document_in_session(
                    session,
                    document_id=document.id,
                    ingestion_run_id=run_id,
                    document=document,
                    pages=page_rows,
                )
            session.commit()

            return {
                "action": "processed",
                "pages_extracted": len(page_rows),
                "empty_pages": extracted.empty_page_count,
                "failed_pages": extracted.failed_page_count,
                "passages_generated": len(chunks),
                "page_spans_generated": span_count,
                "needs_ocr": extracted.needs_ocr,
            }

    def _record_document_failure(
        self,
        item: DiscoveredPdf,
        *,
        run_id: uuid.UUID,
        error_msg: str,
    ) -> None:
        """Persist document failure state safely without altering unrelated rows."""
        file_size_bytes = item.file_path.stat().st_size if item.file_path.exists() else 0
        sha256_hash = compute_sha256(item.file_path) if item.file_path.exists() else ("0" * 64)

        with self._session_factory() as session:
            doc_repo = DocumentRepository(session)
            existing, _ = _find_existing_document(doc_repo, item, sha256_hash)
            if existing is None:
                doc_repo.create_document(
                    cnr=item.cnr,
                    original_filename=item.original_filename,
                    local_filename=item.local_filename,
                    relative_path=item.relative_path,
                    s3_uri=item.s3_uri,
                    sha256_hash=sha256_hash,
                    file_size_bytes=file_size_bytes,
                    court_name=item.court_name,
                    aws_court_code=item.aws_court_code,
                    aws_bench=item.aws_bench,
                    bench_label=item.bench_label,
                    year=item.year,
                    case_title=item.case_title,
                    case_type=item.case_type,
                    case_number=item.case_number,
                    parquet_decision_date=item.parquet_decision_date,
                    filename_date=item.filename_date,
                    disposal_nature=item.disposal_nature,
                    document_type=DocumentType.UNKNOWN,
                    document_type_basis="Conservative ingestion default.",
                    commercial_status=item.commercial_status,
                    is_human_reviewed=False,
                    processing_status=ProcessingStatus.FAILED,
                    processing_error=error_msg,
                    latest_ingestion_run_id=run_id,
                )
            else:
                doc_repo.update_processing_status(
                    existing.id,
                    processing_status=ProcessingStatus.FAILED,
                    processing_error=error_msg,
                    latest_ingestion_run_id=run_id,
                )
            session.commit()

    def _write_report(self, summary: IngestionSummary) -> None:
        assert self._report_dir is not None
        self._report_dir.mkdir(parents=True, exist_ok=True)
        report_path = self._report_dir / f"ingestion_{summary.run_id}.json"
        report_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
