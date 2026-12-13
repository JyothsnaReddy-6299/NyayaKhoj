"""CLI command for idempotent, provenance-preserving legal metadata extraction."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

# Allow running directly as `python cli/extract_metadata.py` from backend/
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.core.logging import configure_logging
from app.db.session import get_session_factory
from app.ingestion.metadata_service import MetadataEnrichmentService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract structured legal metadata from ingested NyayaKhoj judgment pages.",
    )
    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
        help="Optional UUID of a single document to process.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of documents to process.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-create a deterministic metadata version even if values match current version.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run extraction without committing PostgreSQL changes.",
    )
    args = parser.parse_args(argv)

    configure_logging()
    doc_uuid = uuid.UUID(args.document_id) if args.document_id else None
    report_dir = _BACKEND_ROOT.parent / "data" / "reports"

    service = MetadataEnrichmentService(
        get_session_factory(),
        report_dir=report_dir,
    )
    summary = service.run(
        document_id=doc_uuid,
        limit=args.limit,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(asdict(summary), indent=2))
    return 1 if summary.docs_failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
