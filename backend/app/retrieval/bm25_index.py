"""BM25 keyword index builder, persistence, staleness detector, and searcher."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories import PassageRepository
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.schemas import IndexStatusInfo

TOKENIZER_VERSION = "legal-alnum-v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./\-][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[./\-]")


def tokenize_legal_text(text: str) -> list[str]:
    """Tokenize legal text while preserving case numbers, sections, and identifiers.

    Compound tokens containing '.', '/', or '-' (e.g. '217/2022', 'o.m.p') are retained
    as full tokens and also split into meaningful sub-parts (length >= 2 or numeric) so
    both exact and partial legal queries match reliably.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw_token in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw_token)
        if any(sep in raw_token for sep in (".", "/", "-")):
            for part in _SPLIT_RE.split(raw_token):
                if part and (len(part) >= 2 or part.isdigit()):
                    tokens.append(part)
    return tokens


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(target)


class BM25IndexManager:
    """Manages rebuildable BM25 index artifacts under data/indexes/bm25/."""

    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir.resolve()
        self._corpus_path = self._index_dir / "bm25_corpus.json"
        self._manifest_path = self._index_dir / "manifest.json"
        self._cached_version: str | None = None
        self._cached_bm25: BM25Okapi | None = None
        self._cached_passage_ids: list[int] = []
        self._cached_manifest: dict[str, Any] = {}

    def build_from_db(self, session_factory: sessionmaker[Session]) -> dict[str, Any]:
        """Build and persist the BM25 index from PostgreSQL passages."""
        with session_factory() as session:
            passage_repo = PassageRepository(session)
            passages = passage_repo.list_all_ordered()
            corpus_checksum, passage_count = passage_repo.compute_corpus_checksum()

        if passage_count == 0:
            raise ValueError("Cannot build BM25 index: PostgreSQL contains 0 passages.")

        passage_ids: list[int] = []
        tokenized_corpus: list[list[str]] = []
        for passage in passages:
            passage_ids.append(int(passage.id))
            tokenized_corpus.append(tokenize_legal_text(passage.content))

        created_at = datetime.now(timezone.utc).isoformat()
        index_version = f"bm25_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{corpus_checksum[:8]}"

        manifest: dict[str, Any] = {
            "index_type": "bm25",
            "index_version": index_version,
            "tokenizer_version": TOKENIZER_VERSION,
            "passage_count": passage_count,
            "corpus_checksum": corpus_checksum,
            "created_at": created_at,
        }
        corpus_payload = {
            "index_version": index_version,
            "passage_ids": passage_ids,
            "tokenized_corpus": tokenized_corpus,
        }

        _atomic_write_text(self._corpus_path, json.dumps(corpus_payload))
        _atomic_write_text(self._manifest_path, json.dumps(manifest, indent=2))
        self.invalidate_cache()
        return manifest

    def invalidate_cache(self) -> None:
        self._cached_version = None
        self._cached_bm25 = None
        self._cached_passage_ids = []
        self._cached_manifest = {}

    def check_status(self, session_factory: sessionmaker[Session]) -> IndexStatusInfo:
        """Inspect BM25 index availability and detect corpus/tokenizer staleness."""
        with session_factory() as session:
            db_checksum, db_count = PassageRepository(session).compute_corpus_checksum()

        if not self._corpus_path.exists() or not self._manifest_path.exists():
            return IndexStatusInfo(
                index_type="bm25",
                status="missing",
                reason="BM25 index files not found. Run: python cli/build_indexes.py --bm25",
                index_version=None,
                passage_count=None,
                db_passage_count=db_count,
                manifest_checksum=None,
                db_corpus_checksum=db_checksum,
            )

        try:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return IndexStatusInfo(
                index_type="bm25",
                status="stale",
                reason=f"Corrupt BM25 manifest ({type(exc).__name__}). Rebuild required.",
                index_version=None,
                passage_count=None,
                db_passage_count=db_count,
                manifest_checksum=None,
                db_corpus_checksum=db_checksum,
            )

        manifest_checksum = manifest.get("corpus_checksum")
        tokenizer_ver = manifest.get("tokenizer_version")
        index_version = manifest.get("index_version")
        passage_count = manifest.get("passage_count")

        if tokenizer_ver != TOKENIZER_VERSION:
            return IndexStatusInfo(
                index_type="bm25",
                status="stale",
                reason=f"Tokenizer version mismatch (index={tokenizer_ver}, current={TOKENIZER_VERSION}).",
                index_version=index_version,
                passage_count=passage_count,
                db_passage_count=db_count,
                manifest_checksum=manifest_checksum,
                db_corpus_checksum=db_checksum,
                created_at=manifest.get("created_at"),
            )

        if manifest_checksum != db_checksum or passage_count != db_count:
            return IndexStatusInfo(
                index_type="bm25",
                status="stale",
                reason="BM25 index is stale relative to PostgreSQL passages. Rebuild required.",
                index_version=index_version,
                passage_count=passage_count,
                db_passage_count=db_count,
                manifest_checksum=manifest_checksum,
                db_corpus_checksum=db_checksum,
                created_at=manifest.get("created_at"),
            )

        return IndexStatusInfo(
            index_type="bm25",
            status="ready",
            reason="BM25 index matches current PostgreSQL corpus.",
            index_version=index_version,
            passage_count=passage_count,
            db_passage_count=db_count,
            manifest_checksum=manifest_checksum,
            db_corpus_checksum=db_checksum,
            created_at=manifest.get("created_at"),
        )

    def _ensure_loaded(self, session_factory: sessionmaker[Session]) -> tuple[BM25Okapi, list[int], dict[str, Any]]:
        status = self.check_status(session_factory)
        if status.status == "missing":
            raise IndexMissingError(status.reason)
        if status.status == "stale":
            raise IndexStaleError(status.reason)

        if self._cached_bm25 is not None and self._cached_version == status.index_version:
            return (self._cached_bm25, self._cached_passage_ids, self._cached_manifest)

        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        corpus_payload = json.loads(self._corpus_path.read_text(encoding="utf-8"))
        passage_ids = [int(pid) for pid in corpus_payload["passage_ids"]]
        tokenized_corpus: list[list[str]] = corpus_payload["tokenized_corpus"]

        if len(passage_ids) != len(tokenized_corpus):
            raise IndexStaleError("BM25 corpus passage_ids length mismatch. Rebuild required.")

        bm25 = BM25Okapi(tokenized_corpus)
        self._cached_bm25 = bm25
        self._cached_passage_ids = passage_ids
        self._cached_manifest = manifest
        self._cached_version = status.index_version
        return (bm25, passage_ids, manifest)

    def search(
        self,
        query: str,
        *,
        top_k: int,
        session_factory: sessionmaker[Session],
        allowed_passage_ids: set[int] | None = None,
    ) -> tuple[list[tuple[int, float]], dict[str, Any]]:
        """Execute BM25 search and return [(passage_id, score), ...] plus manifest metadata."""
        bm25, passage_ids, manifest = self._ensure_loaded(session_factory)
        if allowed_passage_ids is not None and len(allowed_passage_ids) == 0:
            return ([], manifest)

        query_tokens = tokenize_legal_text(query)
        if not query_tokens:
            return ([], manifest)

        scores = bm25.get_scores(query_tokens)
        scored_pairs = []
        for idx in range(len(passage_ids)):
            pid = passage_ids[idx]
            if allowed_passage_ids is not None and pid not in allowed_passage_ids:
                continue
            score = float(scores[idx])
            if score > 0.0:
                scored_pairs.append((pid, score))
        scored_pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return (scored_pairs[:top_k], manifest)
