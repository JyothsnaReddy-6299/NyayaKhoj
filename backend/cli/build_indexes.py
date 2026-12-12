"""CLI command to inspect index status or rebuild BM25 and FAISS indexes."""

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
from app.retrieval.bm25_index import BM25IndexManager  # noqa: E402
from app.retrieval.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingSyncService,
    create_embedding_provider,
)
from app.retrieval.faiss_index import FaissIndexManager  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manage BM25 and FAISS retrieval indexes under data/indexes/."
    )
    parser.add_argument("--bm25", action="store_true", help="Rebuild BM25 index from PostgreSQL.")
    parser.add_argument("--faiss", action="store_true", help="Rebuild FAISS index from PostgreSQL embeddings.")
    parser.add_argument("--all", action="store_true", help="Rebuild both BM25 and FAISS indexes.")
    parser.add_argument(
        "--embed-missing",
        action="store_true",
        help="Generate missing embeddings before rebuilding FAISS index.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Inspect BM25 and FAISS index status and staleness.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Passages per embedding API batch when --embed-missing is set (default: 4).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to pause between embedding batches when --embed-missing is set (default: 2.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    if not settings.get_database_url():
        print("ERROR: DATABASE_URL is not configured.", file=sys.stderr)
        return 1

    if not any([args.bm25, args.faiss, args.all, args.status]):
        args.status = True

    session_factory = get_session_factory()
    bm25_manager = BM25IndexManager(settings.indexes_dir / "bm25")
    faiss_manager = FaissIndexManager(settings.indexes_dir / "faiss")

    output: dict[str, object] = {}

    if args.status:
        bm25_status = bm25_manager.check_status(session_factory)
        faiss_status = faiss_manager.check_status(
            session_factory,
            expected_provider=settings.resolved_embedding_provider,
            expected_model=settings.resolved_embedding_model,
            expected_dim=settings.resolved_embedding_dim,
        )
        output["status"] = {
            "bm25": asdict(bm25_status),
            "faiss": asdict(faiss_status),
        }

    if args.bm25 or args.all:
        output["bm25_build"] = bm25_manager.build_from_db(session_factory)

    if args.faiss or args.all:
        if args.embed_missing:
            try:
                provider = create_embedding_provider(settings)
                sync_summary = EmbeddingSyncService(
                    session_factory,
                    provider,
                    batch_size=args.batch_size,
                    inter_batch_delay_seconds=args.delay,
                ).sync_missing_embeddings()
                output["embedding_sync"] = asdict(sync_summary)
            except EmbeddingError as exc:
                print(f"ERROR during embedding sync: {exc}", file=sys.stderr)
                if output:
                    print(json.dumps(output, indent=2))
                return 2

        try:
            output["faiss_build"] = faiss_manager.build_from_db(
                session_factory,
                provider=settings.resolved_embedding_provider,
                model=settings.resolved_embedding_model,
                dimensions=settings.resolved_embedding_dim,
            )
        except ValueError as exc:
            print(f"ERROR during FAISS build: {exc}", file=sys.stderr)
            if output:
                print(json.dumps(output, indent=2))
            return 3

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
