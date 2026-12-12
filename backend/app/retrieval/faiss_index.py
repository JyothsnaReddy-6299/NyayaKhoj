"""FAISS CPU semantic index builder, persistence, staleness detector, and searcher."""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories import PassageEmbeddingRepository, PassageRepository
from app.retrieval.exceptions import IndexMissingError, IndexStaleError
from app.retrieval.schemas import IndexStatusInfo


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(target)


class FaissIndexManager:
    """Manages rebuildable FAISS CPU IndexIDMap2 artifacts under data/indexes/faiss/."""

    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir.resolve()
        self._index_path = self._index_dir / "index.faiss"
        self._manifest_path = self._index_dir / "manifest.json"
        self._cached_version: str | None = None
        self._cached_index: faiss.Index | None = None
        self._cached_manifest: dict[str, Any] = {}

    def build_from_db(
        self,
        session_factory: sessionmaker[Session],
        *,
        provider: str,
        model: str,
        dimensions: int,
    ) -> dict[str, Any]:
        """Build and persist FAISS IndexIDMap2(IndexFlatIP) from PostgreSQL embeddings."""
        with session_factory() as session:
            passage_repo = PassageRepository(session)
            emb_repo = PassageEmbeddingRepository(session)

            passages = passage_repo.list_all_ordered()
            corpus_checksum, passage_count = passage_repo.compute_corpus_checksum()
            emb_map = emb_repo.get_existing_key_map(
                provider=provider,
                model=model,
                dimensions=dimensions,
            )

        if passage_count == 0:
            raise ValueError("Cannot build FAISS index: PostgreSQL contains 0 passages.")

        missing_ids = [p.id for p in passages if (p.id, p.content_hash) not in emb_map]
        if missing_ids:
            raise ValueError(
                f"Cannot build FAISS index: {len(missing_ids)} passage(s) are missing embeddings "
                f"for provider={provider}, model={model}, dim={dimensions}. "
                "Run `python cli/generate_embeddings.py` first."
            )

        vectors: list[np.ndarray] = []
        ids: list[int] = []
        for passage in passages:
            emb_row = emb_map[(passage.id, passage.content_hash)]
            vec = np.frombuffer(emb_row.vector_data, dtype="<f4").copy()
            if vec.shape != (dimensions,) or not np.all(np.isfinite(vec)):
                raise ValueError(
                    f"Stored embedding for passage_id={passage.id} has invalid shape/values."
                )
            vectors.append(vec)
            ids.append(int(passage.id))

        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        faiss.normalize_L2(matrix)
        id_array = np.asarray(ids, dtype=np.int64)

        base_index = faiss.IndexFlatIP(dimensions)
        id_index = faiss.IndexIDMap2(base_index)
        id_index.add_with_ids(matrix, id_array)

        self._index_dir.mkdir(parents=True, exist_ok=True)
        # Write via temp file in same directory for atomic swap
        fd, tmp_name = tempfile.mkstemp(prefix="index_", suffix=".faiss.tmp", dir=str(self._index_dir))
        os.close(fd)
        tmp_index_path = Path(tmp_name)
        try:
            faiss.write_index(id_index, str(tmp_index_path))
            tmp_index_path.replace(self._index_path)
        finally:
            if tmp_index_path.exists():
                tmp_index_path.unlink()

        created_at = datetime.now(timezone.utc).isoformat()
        index_version = f"faiss_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{corpus_checksum[:8]}"
        manifest: dict[str, Any] = {
            "index_type": "faiss",
            "index_version": index_version,
            "embedding_provider": provider,
            "embedding_model": model,
            "embedding_dim": dimensions,
            "passage_count": passage_count,
            "corpus_checksum": corpus_checksum,
            "created_at": created_at,
        }
        _atomic_write_text(self._manifest_path, json.dumps(manifest, indent=2))
        self.invalidate_cache()
        return manifest

    def invalidate_cache(self) -> None:
        self._cached_version = None
        self._cached_index = None
        self._cached_manifest = {}

    def check_status(
        self,
        session_factory: sessionmaker[Session],
        *,
        expected_provider: str,
        expected_model: str,
        expected_dim: int,
    ) -> IndexStatusInfo:
        """Inspect FAISS index availability and detect corpus or embedding config staleness."""
        with session_factory() as session:
            db_checksum, db_count = PassageRepository(session).compute_corpus_checksum()

        if not self._index_path.exists() or not self._manifest_path.exists():
            return IndexStatusInfo(
                index_type="faiss",
                status="missing",
                reason="FAISS index files not found. Run: python cli/build_indexes.py --faiss",
                index_version=None,
                passage_count=None,
                db_passage_count=db_count,
                manifest_checksum=None,
                db_corpus_checksum=db_checksum,
                embedding_provider=expected_provider,
                embedding_model=expected_model,
                embedding_dim=expected_dim,
            )

        try:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return IndexStatusInfo(
                index_type="faiss",
                status="stale",
                reason=f"Corrupt FAISS manifest ({type(exc).__name__}). Rebuild required.",
                index_version=None,
                passage_count=None,
                db_passage_count=db_count,
                manifest_checksum=None,
                db_corpus_checksum=db_checksum,
            )

        manifest_checksum = manifest.get("corpus_checksum")
        index_version = manifest.get("index_version")
        passage_count = manifest.get("passage_count")
        m_provider = manifest.get("embedding_provider")
        m_model = manifest.get("embedding_model")
        m_dim = manifest.get("embedding_dim")

        if (m_provider, m_model, m_dim) != (expected_provider, expected_model, expected_dim):
            return IndexStatusInfo(
                index_type="faiss",
                status="stale",
                reason=(
                    f"FAISS embedding config mismatch (index={m_provider}/{m_model}/{m_dim}, "
                    f"configured={expected_provider}/{expected_model}/{expected_dim})."
                ),
                index_version=index_version,
                passage_count=passage_count,
                db_passage_count=db_count,
                manifest_checksum=manifest_checksum,
                db_corpus_checksum=db_checksum,
                embedding_provider=m_provider,
                embedding_model=m_model,
                embedding_dim=m_dim,
                created_at=manifest.get("created_at"),
            )

        if manifest_checksum != db_checksum or passage_count != db_count:
            return IndexStatusInfo(
                index_type="faiss",
                status="stale",
                reason="FAISS index is stale relative to PostgreSQL passages. Rebuild required.",
                index_version=index_version,
                passage_count=passage_count,
                db_passage_count=db_count,
                manifest_checksum=manifest_checksum,
                db_corpus_checksum=db_checksum,
                embedding_provider=m_provider,
                embedding_model=m_model,
                embedding_dim=m_dim,
                created_at=manifest.get("created_at"),
            )

        return IndexStatusInfo(
            index_type="faiss",
            status="ready",
            reason="FAISS index matches current PostgreSQL corpus and embedding config.",
            index_version=index_version,
            passage_count=passage_count,
            db_passage_count=db_count,
            manifest_checksum=manifest_checksum,
            db_corpus_checksum=db_checksum,
            embedding_provider=m_provider,
            embedding_model=m_model,
            embedding_dim=m_dim,
            created_at=manifest.get("created_at"),
        )

    def _ensure_loaded(
        self,
        session_factory: sessionmaker[Session],
        *,
        expected_provider: str,
        expected_model: str,
        expected_dim: int,
    ) -> tuple[faiss.Index, dict[str, Any]]:
        status = self.check_status(
            session_factory,
            expected_provider=expected_provider,
            expected_model=expected_model,
            expected_dim=expected_dim,
        )
        if status.status == "missing":
            raise IndexMissingError(status.reason)
        if status.status == "stale":
            raise IndexStaleError(status.reason)

        if self._cached_index is not None and self._cached_version == status.index_version:
            return (self._cached_index, self._cached_manifest)

        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(self._index_path))
        if index.ntotal != status.db_passage_count:
            raise IndexStaleError(
                f"FAISS vector count ({index.ntotal}) differs from DB passage count ({status.db_passage_count})."
            )

        self._cached_index = index
        self._cached_manifest = manifest
        self._cached_version = status.index_version
        return (index, manifest)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int,
        session_factory: sessionmaker[Session],
        expected_provider: str,
        expected_model: str,
        expected_dim: int,
        allowed_passage_ids: set[int] | None = None,
    ) -> tuple[list[tuple[int, float]], dict[str, Any]]:
        """Search FAISS IndexIDMap2 and return [(passage_id, cosine_similarity), ...]."""
        index, manifest = self._ensure_loaded(
            session_factory,
            expected_provider=expected_provider,
            expected_model=expected_model,
            expected_dim=expected_dim,
        )
        if index.ntotal == 0 or (allowed_passage_ids is not None and len(allowed_passage_ids) == 0):
            return ([], manifest)

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, expected_dim).copy()
        faiss.normalize_L2(q)

        if allowed_passage_ids is not None:
            k = min(top_k, len(allowed_passage_ids), int(index.ntotal))
            selector = faiss.IDSelectorBatch(sorted(allowed_passage_ids))
            search_params = faiss.SearchParameters(sel=selector)
            similarities, ids = index.search(q, k, params=search_params)
        else:
            k = min(top_k, int(index.ntotal))
            similarities, ids = index.search(q, k)

        results: list[tuple[int, float]] = []
        for sim, pid in zip(similarities[0], ids[0], strict=True):
            if int(pid) == -1:
                continue
            results.append((int(pid), float(sim)))
        return (results, manifest)
