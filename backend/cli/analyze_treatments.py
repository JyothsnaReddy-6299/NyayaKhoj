"""CLI command for incremental, evidence-grounded judicial treatment analysis."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

# Allow running directly as `python cli/analyze_treatments.py` from backend/
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import get_session_factory
from app.generation.treatment_analyzer import TreatmentAnalysisService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze judicial treatment for resolved citation relationships in NyayaKhoj.",
    )
    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
        help="Optional UUID of a single source or target document to scope analysis.",
    )
    parser.add_argument(
        "--edge-id",
        type=str,
        default=None,
        help="Optional UUID of a single citation edge to analyze.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum resolved citation occurrences to analyze in this run (default: 10).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to pause between Groq requests to respect rate limits (default: 1.5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect eligible pending citations without calling Groq or mutating PostgreSQL.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-analyze even completed verified citation treatments.",
    )
    parser.add_argument(
        "--no-retry-failed",
        action="store_true",
        help="Skip occurrences that previously failed.",
    )
    parser.add_argument(
        "--include-insufficient",
        action="store_true",
        help="Retry occurrences previously marked insufficient_evidence.",
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = get_settings()
    service = TreatmentAnalysisService(
        settings=settings,
        session_factory=get_session_factory(),
    )
    summary = service.analyze_corpus(
        document_id=uuid.UUID(args.document_id) if args.document_id else None,
        edge_id=uuid.UUID(args.edge_id) if args.edge_id else None,
        limit=max(1, args.limit),
        dry_run=args.dry_run,
        force=args.force,
        retry_failed=not args.no_retry_failed,
        include_insufficient=args.include_insufficient,
        delay_seconds=max(0.0, args.delay),
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
