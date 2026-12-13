"""CLI command for idempotent citation extraction and precedent graph population."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

# Allow running directly as `python cli/extract_citations.py` from backend/
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.core.logging import configure_logging
from app.db.session import get_session_factory
from app.services.citation_pipeline import CitationPipelineService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract case-law citations from ingested NyayaKhoj documents and update citation graph.",
    )
    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
        help="Optional UUID of a single document to process independently.",
    )
    args = parser.parse_args(argv)

    configure_logging()
    doc_uuid = uuid.UUID(args.document_id) if args.document_id else None

    service = CitationPipelineService(get_session_factory())
    report = service.process_documents(document_id=doc_uuid)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
