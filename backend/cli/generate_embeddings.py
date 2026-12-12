"""CLI command to generate missing passage embeddings in PostgreSQL."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.session import get_session_factory  # noqa: E402
from app.retrieval.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingSyncService,
    create_embedding_provider,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate missing passage embeddings using the configured EmbeddingProvider."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of passages per embedding API batch (default: 4).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to pause between embedding batches (default: 2.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    if not settings.get_database_url():
        print("ERROR: DATABASE_URL is not configured.", file=sys.stderr)
        return 1

    try:
        provider = create_embedding_provider(settings)
        service = EmbeddingSyncService(
            get_session_factory(),
            provider,
            batch_size=args.batch_size,
            inter_batch_delay_seconds=args.delay,
        )
        summary = service.sync_missing_embeddings()
    except EmbeddingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
