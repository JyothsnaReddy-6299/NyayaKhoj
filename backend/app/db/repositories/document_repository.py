"""Repository for documents persistence."""

import uuid
from datetime import date

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models.document import Document
from app.db.models.enums import CommercialStatus, DocumentType, ProcessingStatus
from app.db.models.passage import Passage
from app.db.repositories.base import BaseRepository


def _escape_like_pattern(term: str) -> str:
    """Escape SQL LIKE wildcards ('%', '_') and the escape backslash itself."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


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

    def get_by_s3_uri(self, s3_uri: str) -> Document | None:
        stmt = select(Document).where(Document.s3_uri == s3_uri)
        return self._session.scalar(stmt)

    def get_by_case_identity(
        self,
        *,
        case_number: str,
        court_name: str,
        decision_date: date,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.case_number == case_number,
            Document.court_name == court_name,
            Document.parquet_decision_date == decision_date,
        )
        return self._session.scalar(stmt)

    def list_by_court_and_year(
        self,
        *,
        court_name: str | None,
        year: int | None,
    ) -> list[Document]:
        stmt = select(Document)
        if court_name is not None:
            stmt = stmt.where(Document.court_name == court_name)
        if year is not None:
            stmt = stmt.where(Document.year == year)
        return list(self._session.scalars(stmt).all())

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

    def list_catalog_documents(
        self,
        *,
        court: str | None = None,
        year: int | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[tuple[Document, int]], int]:
        """Return paginated documents paired with passage counts and total filtered count."""
        passage_counts_sq = (
            select(
                Passage.document_id.label("doc_id"),
                func.count(Passage.id).label("passage_count"),
            )
            .group_by(Passage.document_id)
            .subquery()
        )

        filters = []
        if court is not None and court.strip():
            filters.append(
                func.lower(Document.court_name) == court.strip().lower()
            )
        if year is not None:
            filters.append(Document.year == year)
        if search is not None and search.strip():
            escaped = _escape_like_pattern(search.strip())
            pattern = f"%{escaped}%"
            filters.append(
                or_(
                    Document.original_filename.ilike(pattern, escape="\\"),
                    Document.case_title.ilike(pattern, escape="\\"),
                    Document.case_number.ilike(pattern, escape="\\"),
                )
            )

        count_stmt = select(func.count(Document.id))
        if filters:
            count_stmt = count_stmt.where(*filters)
        total = int(self._session.scalar(count_stmt) or 0)

        rows_stmt = (
            select(
                Document,
                func.coalesce(passage_counts_sq.c.passage_count, 0).label("passage_count"),
            )
            .outerjoin(passage_counts_sq, Document.id == passage_counts_sq.c.doc_id)
        )
        if filters:
            rows_stmt = rows_stmt.where(*filters)

        rows_stmt = (
            rows_stmt.order_by(
                Document.year.desc().nullslast(),
                Document.original_filename.asc(),
            )
            .offset(offset)
            .limit(limit)
        )

        rows = [
            (doc, int(passage_count))
            for doc, passage_count in self._session.execute(rows_stmt).all()
        ]
        return (rows, total)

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

    def update_extracted_metadata(
        self,
        document_id: uuid.UUID,
        *,
        court_name: str | None = None,
        bench_label: str | None = None,
        case_type: str | None = None,
        case_number: str | None = None,
        extracted_order_date: date | None = None,
        disposal_nature: str | None = None,
        document_type: DocumentType | None = None,
        document_type_basis: str | None = None,
    ) -> Document | None:
        """Apply conservative rule-extracted metadata to a document without altering verified fields."""
        document = self.get_by_id(document_id)
        if document is None or document.is_human_reviewed:
            return document

        if document.court_name is None and court_name:
            document.court_name = court_name
        if document.bench_label is None and bench_label:
            document.bench_label = bench_label
        if document.case_type is None and case_type:
            document.case_type = case_type
        if document.case_number is None and case_number:
            document.case_number = case_number
        if extracted_order_date is not None:
            document.extracted_order_date = extracted_order_date
        if document.disposal_nature is None and disposal_nature:
            document.disposal_nature = disposal_nature
        if document_type is not None:
            document.document_type = document_type
        if document_type_basis is not None:
            document.document_type_basis = document_type_basis

        self._session.flush()
        return document

    def get_filter_facets(self) -> dict[str, object]:
        """Return live distinct metadata facet values and document counts from PostgreSQL."""
        total_documents = int(
            self._session.scalar(select(func.count(Document.id))) or 0
        )

        court_rows = self._session.execute(
            select(Document.court_name, func.count(Document.id))
            .where(Document.court_name.is_not(None))
            .group_by(Document.court_name)
            .order_by(func.count(Document.id).desc(), Document.court_name.asc())
        ).all()
        missing_court = int(
            self._session.scalar(
                select(func.count(Document.id)).where(Document.court_name.is_(None))
            )
            or 0
        )

        year_rows = self._session.execute(
            select(Document.year, func.count(Document.id))
            .where(Document.year.is_not(None))
            .group_by(Document.year)
            .order_by(Document.year.desc())
        ).all()
        missing_year = int(
            self._session.scalar(
                select(func.count(Document.id)).where(Document.year.is_(None))
            )
            or 0
        )

        bench_expr = func.coalesce(Document.bench_label, Document.aws_bench)
        bench_rows = self._session.execute(
            select(bench_expr, func.count(Document.id))
            .where(bench_expr.is_not(None))
            .group_by(bench_expr)
            .order_by(func.count(Document.id).desc(), bench_expr.asc())
        ).all()
        missing_bench = int(
            self._session.scalar(
                select(func.count(Document.id)).where(bench_expr.is_(None))
            )
            or 0
        )

        doc_type_rows = self._session.execute(
            select(Document.document_type, func.count(Document.id))
            .group_by(Document.document_type)
            .order_by(func.count(Document.id).desc(), Document.document_type.asc())
        ).all()

        comm_status_rows = self._session.execute(
            select(Document.commercial_status, func.count(Document.id))
            .group_by(Document.commercial_status)
            .order_by(func.count(Document.id).desc(), Document.commercial_status.asc())
        ).all()

        return {
            "total_documents": total_documents,
            "courts": [{"value": str(val), "document_count": int(cnt)} for val, cnt in court_rows],
            "years": [{"value": int(val), "document_count": int(cnt)} for val, cnt in year_rows],
            "benches": [{"value": str(val), "document_count": int(cnt)} for val, cnt in bench_rows],
            "document_types": [
                {
                    "value": val.value if hasattr(val, "value") else str(val),
                    "document_count": int(cnt),
                }
                for val, cnt in doc_type_rows
            ],
            "commercial_statuses": [
                {
                    "value": val.value if hasattr(val, "value") else str(val),
                    "document_count": int(cnt),
                }
                for val, cnt in comm_status_rows
            ],
            "missing_counts": {
                "court": missing_court,
                "year": missing_year,
                "bench": missing_bench,
            },
        }
