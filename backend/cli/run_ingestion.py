"""CLI entrypoint for Phase 2 PDF ingestion into PostgreSQL."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.session import get_session_factory  # noqa: E402
from app.ingestion.manifest_loader import discover_selected_pdfs  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest selected Indian High Court PDFs into PostgreSQL."
    )
    parser.add_argument(
        "--pdf-subdir",
        default="judgments/selected_2024_2025",
        help="Subdirectory under DATASET_ROOT containing PDFs (default: judgments/selected_2024_2025).",
    )
    parser.add_argument(
        "--candidate-csv",
        default="selected_30_commercial_candidates.csv",
        help="Candidate CSV relative to DATASET_ROOT (default: selected_30_commercial_candidates.csv).",
    )
    parser.add_argument(
        "--reparse",
        action="store_true",
        help="Re-extract pages and re-chunk passages even if SHA-256 is unchanged.",
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Discover PDFs and print metadata matching summary without writing to the database.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    pdf_subdir = Path(args.pdf_subdir)
    candidate_csv = Path(args.candidate_csv)

    if args.discover_only:
        items = discover_selected_pdfs(
            settings.dataset_root,
            pdf_subdir=pdf_subdir,
            candidate_csv_relpath=candidate_csv,
        )
        matched = sum(1 for i in items if i.metadata_seed is not None)
        print(f"Discovered PDFs: {len(items)} (matched in CSV: {matched}, unmatched: {len(items) - matched})")
        for item in items[:5]:
            print(f"  - {item.local_filename} -> {item.original_filename} [{item.commercial_status.value}]")
        return 0

    if not settings.get_database_url():
        print("ERROR: DATABASE_URL is not configured in backend/.env or environment.", file=sys.stderr)
        return 1

    report_dir = PROJECT_ROOT / "data" / "ingestion_reports"
    pipeline = IngestionPipeline(
        get_session_factory(),
        dataset_root=settings.dataset_root,
        report_dir=report_dir,
    )
    summary = pipeline.run(
        pdf_subdir=pdf_subdir,
        candidate_csv_relpath=candidate_csv,
        reparse=args.reparse,
    )

    print(json.dumps(asdict(summary), indent=2))
    print(f"\nReport saved under: {report_dir}")
    return 0 if summary.docs_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
