"""Initial Phase 1 schema: ingestion_runs, documents, document_metadata.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-12 18:35:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create ingestion_runs, documents, and document_metadata tables."""
    op.create_table(
        "ingestion_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "run_type",
            sa.String(length=32),
            server_default="incremental",
            nullable=False,
        ),
        sa.Column("source_manifest", sa.Text(), nullable=True),
        sa.Column("parser_version", sa.String(length=64), nullable=True),
        sa.Column("chunker_version", sa.String(length=64), nullable=True),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default="running",
            nullable=False,
        ),
        sa.Column("docs_discovered", sa.Integer(), server_default="0", nullable=False),
        sa.Column("docs_processed", sa.Integer(), server_default="0", nullable=False),
        sa.Column("docs_skipped", sa.Integer(), server_default="0", nullable=False),
        sa.Column("docs_failed", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "run_type IN ('full', 'incremental', 'reparse')",
            name=op.f("ck_ingestion_runs_ingestion_run_type_enum"),
        ),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'partial_failed', 'failed')",
            name=op.f("ck_ingestion_runs_ingestion_run_status_enum"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_runs")),
    )
    op.create_index("ix_ingestion_runs_started_at", "ingestion_runs", ["started_at"], unique=False)
    op.create_index("ix_ingestion_runs_status", "ingestion_runs", ["status"], unique=False)

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("cnr", sa.String(length=64), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("local_filename", sa.String(length=255), nullable=False),
        sa.Column("relative_path", sa.Text(), nullable=False),
        sa.Column("s3_uri", sa.Text(), nullable=True),
        sa.Column("sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("court_name", sa.String(length=255), nullable=True),
        sa.Column("aws_court_code", sa.String(length=32), nullable=True),
        sa.Column("aws_bench", sa.String(length=64), nullable=True),
        sa.Column("bench_label", sa.String(length=128), nullable=True),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("case_title", sa.Text(), nullable=True),
        sa.Column("case_type", sa.String(length=128), nullable=True),
        sa.Column("case_number", sa.String(length=128), nullable=True),
        sa.Column("parquet_decision_date", sa.Date(), nullable=True),
        sa.Column("filename_date", sa.Date(), nullable=True),
        sa.Column("extracted_order_date", sa.Date(), nullable=True),
        sa.Column("disposal_nature", sa.String(length=255), nullable=True),
        sa.Column(
            "document_type",
            sa.String(length=32),
            server_default="unknown",
            nullable=False,
        ),
        sa.Column("document_type_basis", sa.Text(), nullable=True),
        sa.Column(
            "commercial_status",
            sa.String(length=32),
            server_default="unverified",
            nullable=False,
        ),
        sa.Column(
            "is_human_reviewed",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "processing_status",
            sa.String(length=32),
            server_default="pending",
            nullable=False,
        ),
        sa.Column("latest_ingestion_run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "document_type IN ('final_judgment', 'interim_order', 'procedural_order', 'unknown')",
            name=op.f("ck_documents_document_type_enum"),
        ),
        sa.CheckConstraint(
            "commercial_status IN ('candidate', 'verified_commercial', 'non_commercial', 'unverified')",
            name=op.f("ck_documents_commercial_status_enum"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'extracted', 'chunked', 'failed')",
            name=op.f("ck_documents_processing_status_enum"),
        ),
        sa.ForeignKeyConstraint(
            ["latest_ingestion_run_id"],
            ["ingestion_runs.id"],
            name=op.f("fk_documents_latest_ingestion_run_id_ingestion_runs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
    )
    op.create_index("ix_documents_bench_year", "documents", ["aws_bench", "year"], unique=False)
    op.create_index("ix_documents_cnr", "documents", ["cnr"], unique=False)
    op.create_index(
        "ix_documents_doc_type_comm_status",
        "documents",
        ["document_type", "commercial_status"],
        unique=False,
    )
    op.create_index(
        "ix_documents_latest_ingestion_run_id",
        "documents",
        ["latest_ingestion_run_id"],
        unique=False,
    )
    op.create_index("ix_documents_processing_status", "documents", ["processing_status"], unique=False)
    op.create_index("uq_documents_relative_path", "documents", ["relative_path"], unique=True)
    op.create_index("uq_documents_sha256_hash", "documents", ["sha256_hash"], unique=True)

    op.create_table(
        "document_metadata",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column(
            "is_current",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column("ingestion_run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("extraction_method", sa.String(length=32), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=True),
        sa.Column(
            "field_provenance_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "judges",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "petitioners",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "respondents",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "advocates",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "statutes_cited",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "sections_cited",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "case_citations_mentioned",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "legal_issues",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("dispute_category", sa.String(length=255), nullable=True),
        sa.Column("outcome_summary", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "extraction_method IN ('parquet_seed', 'deterministic_rules', 'llm_structured', 'human_curated')",
            name=op.f("ck_document_metadata_extraction_method_enum"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_document_metadata_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ingestion_run_id"],
            ["ingestion_runs.id"],
            name=op.f("fk_document_metadata_ingestion_run_id_ingestion_runs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_metadata")),
        sa.UniqueConstraint("document_id", "version", name="uq_document_metadata_document_version"),
    )
    op.create_index("ix_document_metadata_document_id", "document_metadata", ["document_id"], unique=False)
    op.create_index(
        "ix_document_metadata_extraction_method",
        "document_metadata",
        ["extraction_method"],
        unique=False,
    )
    op.create_index(
        "ix_document_metadata_ingestion_run_id",
        "document_metadata",
        ["ingestion_run_id"],
        unique=False,
    )
    op.create_index(
        "uq_document_metadata_one_current_per_doc",
        "document_metadata",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("is_current = true"),
    )


def downgrade() -> None:
    """Drop Phase 1 tables."""
    op.drop_index(
        "uq_document_metadata_one_current_per_doc",
        table_name="document_metadata",
        postgresql_where=sa.text("is_current = true"),
    )
    op.drop_index("ix_document_metadata_ingestion_run_id", table_name="document_metadata")
    op.drop_index("ix_document_metadata_extraction_method", table_name="document_metadata")
    op.drop_index("ix_document_metadata_document_id", table_name="document_metadata")
    op.drop_table("document_metadata")

    op.drop_index("uq_documents_sha256_hash", table_name="documents")
    op.drop_index("uq_documents_relative_path", table_name="documents")
    op.drop_index("ix_documents_processing_status", table_name="documents")
    op.drop_index("ix_documents_latest_ingestion_run_id", table_name="documents")
    op.drop_index("ix_documents_doc_type_comm_status", table_name="documents")
    op.drop_index("ix_documents_cnr", table_name="documents")
    op.drop_index("ix_documents_bench_year", table_name="documents")
    op.drop_table("documents")

    op.drop_index("ix_ingestion_runs_status", table_name="ingestion_runs")
    op.drop_index("ix_ingestion_runs_started_at", table_name="ingestion_runs")
    op.drop_table("ingestion_runs")
