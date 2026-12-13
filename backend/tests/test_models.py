"""Tests for SQLAlchemy 2.x models, relationships, and PostgreSQL DDL compilation."""

from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db.base import Base
from app.db.models import (
    CommercialStatus,
    Document,
    DocumentMetadata,
    DocumentType,
    ExtractionMethod,
    IngestionRun,
    ProcessingStatus,
)


def test_metadata_registers_phase1_to_phase4_tables() -> None:
    assert set(Base.metadata.tables.keys()) == {
        "ingestion_runs",
        "documents",
        "document_metadata",
        "document_pages",
        "passages",
        "passage_page_spans",
        "passage_embeddings",
        "qa_sessions",
        "qa_turns",
        "qa_citations",
        "citation_edges",
        "extracted_citations",
        "citation_treatments",
    }


def test_conservative_document_defaults() -> None:
    doc = Document(
        original_filename="DLHC010162872024_1_2024-04-01.pdf",
        local_filename="2024_dhcdb_DLHC010162872024_1_2024-04-01.pdf",
        relative_path="judgments/selected_2024_2025/2024_dhcdb_DLHC010162872024_1_2024-04-01.pdf",
        sha256_hash="a" * 64,
        file_size_bytes=137977,
        document_type=DocumentType.UNKNOWN,
        commercial_status=CommercialStatus.UNVERIFIED,
        is_human_reviewed=False,
        processing_status=ProcessingStatus.PENDING,
    )
    assert doc.document_type == DocumentType.UNKNOWN
    assert doc.commercial_status == CommercialStatus.UNVERIFIED
    assert doc.is_human_reviewed is False
    assert doc.processing_status == ProcessingStatus.PENDING


def test_sqlalchemy_relationships_and_metadata_versioning_links() -> None:
    run = IngestionRun(source_manifest="selected_30_commercial_candidates.csv")
    doc = Document(
        original_filename="sample.pdf",
        local_filename="2024_dhcdb_sample.pdf",
        relative_path="judgments/selected_2024_2025/2024_dhcdb_sample.pdf",
        sha256_hash="b" * 64,
        file_size_bytes=1024,
        latest_ingestion_run=run,
    )
    meta_v1 = DocumentMetadata(
        document=doc,
        ingestion_run=run,
        version=1,
        is_current=False,
        extraction_method=ExtractionMethod.PARQUET_SEED,
        field_provenance_json={"judges": {"source": "parquet", "column": "judge"}},
    )
    meta_v2 = DocumentMetadata(
        document=doc,
        ingestion_run=run,
        version=2,
        is_current=True,
        extraction_method=ExtractionMethod.DETERMINISTIC_RULES,
        field_provenance_json={"statutes_cited": {"source": "regex_v1", "page": 1}},
    )

    assert doc in run.documents
    assert meta_v1 in run.metadata_versions
    assert meta_v2 in doc.metadata_versions
    assert doc.latest_ingestion_run is run


def test_postgresql_ddl_compiles_with_jsonb_and_partial_unique_index() -> None:
    pg_dialect = postgresql.dialect()
    ddl_statements: list[str] = []

    for table in Base.metadata.sorted_tables:
        ddl_statements.append(str(CreateTable(table).compile(dialect=pg_dialect)))
        for index in table.indexes:
            ddl_statements.append(str(CreateIndex(index).compile(dialect=pg_dialect)))

    full_ddl = "\n".join(ddl_statements)
    assert "JSONB" in full_ddl
    assert "uq_document_metadata_one_current_per_doc" in full_ddl
    assert "WHERE is_current = true" in full_ddl
    assert "uq_documents_sha256_hash" in full_ddl
    assert "uq_documents_relative_path" in full_ddl
