"""Idempotent ingestion pipeline orchestrating discovery, extraction, chunking, and persistence."""

import hashlib
import json
import logging
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

    def run(
        self,
        *,
        pdf_subdir: Path = Path("judgments") / "selected_2024_2025",
        candidate_csv_relpath: Path = Path("selected_30_commercial_candidates.csv"),
        reparse: bool = False,
    ) -> IngestionSummary:
        """Discover and ingest PDFs cleanly, skipping unchanged SHA-256 documents."""
        run_type = IngestionRunType.REPARSE if reparse else IngestionRunType.INCREMENTAL
        discovered = discover_selected_pdfs(
            self._dataset_root,
            pdf_subdir=pdf_subdir,
            candidate_csv_relpath=candidate_csv_relpath,
        )

        # 1. Create IngestionRun record
        with self._session_factory() as session:
            run_repo = IngestionRunRepository(session)
            run = run_repo.create_run(
                run_type=run_type,
                source_manifest=candidate_csv_relpath.as_posix(),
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

            existing = doc_repo.get_by_relative_path(item.relative_path) or doc_repo.get_by_sha256(
                sha256_hash
            )

            if (
                existing is not None
                and not reparse
                and existing.sha256_hash == sha256_hash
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
                    judges=item.metadata_seed["judges"],
                    dispute_category=item.metadata_seed["dispute_category"],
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
            existing = doc_repo.get_by_relative_path(item.relative_path) or doc_repo.get_by_sha256(
                sha256_hash
            )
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
