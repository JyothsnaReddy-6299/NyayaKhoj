"""Repository for documents persistence."""

import uuid
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.document import Document
from app.db.models.enums import CommercialStatus, DocumentType, ProcessingStatus
from app.db.repositories.base import BaseRepository


class DocumentRepository(BaseRepository[Document]):
    """Encapsulates all SQL queries for documents."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Document)

    def get_by_sha256(self, sha256_hash: str) -> Document | None:
        stmt = select(Document).where(Document.sha256_hash == sha256_hash)
        return self._session.scalar(stmt)

    def get_by_relative_path(self, relative_path: str) -> Document | None:
        stmt = select(Document).where(Document.relative_path == relative_path)
        return self._session.scalar(stmt)

    def list_by_cnr(self, cnr: str) -> list[Document]:
        stmt = select(Document).where(Document.cnr == cnr)
        return list(self._session.scalars(stmt).all())

    def list_documents(
        self,
        *,
        aws_bench: str | None = None,
        year: int | None = None,
        document_type: DocumentType | None = None,
        commercial_status: CommercialStatus | None = None,
        processing_status: ProcessingStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        stmt = select(Document)
        if aws_bench is not None:
            stmt = stmt.where(Document.aws_bench == aws_bench)
        if year is not None:
            stmt = stmt.where(Document.year == year)
        if document_type is not None:
            stmt = stmt.where(Document.document_type == document_type)
        if commercial_status is not None:
            stmt = stmt.where(Document.commercial_status == commercial_status)
        if processing_status is not None:
            stmt = stmt.where(Document.processing_status == processing_status)

        stmt = stmt.order_by(Document.created_at.desc()).offset(offset).limit(limit)
        return list(self._session.scalars(stmt).all())

    def create_document(
        self,
        *,
        original_filename: str,
        local_filename: str,
        relative_path: str,
        sha256_hash: str,
        file_size_bytes: int,
        cnr: str | None = None,
        s3_uri: str | None = None,
        page_count: int | None = None,
        court_name: str | None = None,
        aws_court_code: str | None = None,
        aws_bench: str | None = None,
        bench_label: str | None = None,
        year: int | None = None,
        case_title: str | None = None,
        case_type: str | None = None,
        case_number: str | None = None,
        parquet_decision_date: date | None = None,
        filename_date: date | None = None,
        extracted_order_date: date | None = None,
        disposal_nature: str | None = None,
        document_type: DocumentType = DocumentType.UNKNOWN,
        document_type_basis: str | None = None,
        commercial_status: CommercialStatus = CommercialStatus.UNVERIFIED,
        is_human_reviewed: bool = False,
        processing_status: ProcessingStatus = ProcessingStatus.PENDING,
        needs_ocr: bool = False,
        processing_error: str | None = None,
        latest_ingestion_run_id: uuid.UUID | None = None,
    ) -> Document:
        document = Document(
            cnr=cnr,
            original_filename=original_filename,
            local_filename=local_filename,
            relative_path=relative_path,
            s3_uri=s3_uri,
            sha256_hash=sha256_hash,
            file_size_bytes=file_size_bytes,
            page_count=page_count,
            court_name=court_name,
            aws_court_code=aws_court_code,
            aws_bench=aws_bench,
            bench_label=bench_label,
            year=year,
            case_title=case_title,
            case_type=case_type,
            case_number=case_number,
            parquet_decision_date=parquet_decision_date,
            filename_date=filename_date,
            extracted_order_date=extracted_order_date,
            disposal_nature=disposal_nature,
            document_type=document_type,
            document_type_basis=document_type_basis,
            commercial_status=commercial_status,
            is_human_reviewed=is_human_reviewed,
            processing_status=processing_status,
            needs_ocr=needs_ocr,
            processing_error=processing_error,
            latest_ingestion_run_id=latest_ingestion_run_id,
        )
        self._session.add(document)
        self._session.flush()
        return document

    def update_processing_status(
        self,
        document_id: uuid.UUID,
        *,
        processing_status: ProcessingStatus,
        page_count: int | None = None,
        needs_ocr: bool | None = None,
        processing_error: str | None = None,
        clear_error: bool = False,
        sha256_hash: str | None = None,
        file_size_bytes: int | None = None,
        latest_ingestion_run_id: uuid.UUID | None = None,
    ) -> Document | None:
        document = self.get_by_id(document_id)
        if document is None:
            return None
        document.processing_status = processing_status
        if page_count is not None:
            document.page_count = page_count
        if needs_ocr is not None:
            document.needs_ocr = needs_ocr
        if clear_error:
            document.processing_error = None
        elif processing_error is not None:
            document.processing_error = processing_error
        if sha256_hash is not None:
            document.sha256_hash = sha256_hash
        if file_size_bytes is not None:
            document.file_size_bytes = file_size_bytes
        if latest_ingestion_run_id is not None:
            document.latest_ingestion_run_id = latest_ingestion_run_id
        self._session.flush()
        return document
