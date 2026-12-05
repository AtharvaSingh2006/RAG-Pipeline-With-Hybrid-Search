"""Persistent document catalog plus dense, lexical, and cross-encoder retrieval."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from .config import Settings
from .documents import chunk_sections, extract_sections

log = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "can", "could", "did", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "please", "should", "tell", "that", "the", "this", "to", "was", "what", "when",
    "where", "which", "who", "why", "with", "would", "you",
}


class HybridIndex:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        (self.settings.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        self.db_path = self.settings.data_dir / "catalog.sqlite3"
        self._lock = threading.RLock()
        self._embedder: TextEmbedding | None = None
        self._reranker: TextCrossEncoder | None = None
        self.reranker_error: str | None = None

        if settings.qdrant_url:
            self.qdrant = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
            self.qdrant_mode = "server"
        else:
            self.qdrant = QdrantClient(path=str(settings.data_dir / "qdrant"))
            self.qdrant_mode = "embedded"

        self._init_db()
        self._init_collection()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
        finally:
            connection.close()

    def _init_db(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    suffix TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(filename, sha256)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    locator TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_document_id ON chunks(document_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    filename,
                    locator UNINDEXED,
                    content
                );
                """
            )

    def _init_collection(self) -> None:
        size = TextEmbedding.get_embedding_size(self.settings.embedding_model)
        collections = {item.name for item in self.qdrant.get_collections().collections}
        if self.settings.qdrant_collection not in collections:
            self.qdrant.create_collection(
                collection_name=self.settings.qdrant_collection,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )
            return

        collection = self.qdrant.get_collection(self.settings.qdrant_collection)
        vector_config = collection.config.params.vectors
        existing_size = getattr(vector_config, "size", None)
        if existing_size is None and isinstance(vector_config, dict):
            existing_size = next(iter(vector_config.values())).size if vector_config else None
        if existing_size is not None and existing_size != size:
            raise RuntimeError(
                f"Qdrant collection '{self.settings.qdrant_collection}' has {existing_size}-dimension vectors, "
                f"but model '{self.settings.embedding_model}' needs {size}. Set a new QDRANT_COLLECTION "
                "or clear the existing data before changing embedding models."
            )

    @property
    def embedder(self) -> TextEmbedding:
        if self._embedder is None:
            log.info("Loading embedding model %s", self.settings.embedding_model)
            self._embedder = TextEmbedding(model_name=self.settings.embedding_model)
        return self._embedder

    @property
    def reranker(self) -> TextCrossEncoder:
        if self._reranker is None:
            log.info("Loading reranker model %s", self.settings.reranker_model)
            self._reranker = TextCrossEncoder(model_name=self.settings.reranker_model)
        return self._reranker

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT id, filename, suffix, size_bytes, chunk_count, created_at "
                "FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def stats(self) -> dict[str, int]:
        with self._connect() as connection:
            documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": int(documents), "chunks": int(chunks)}

    def model_status(self) -> dict[str, str | bool | None]:
        return {
            "embedding_model": self.settings.embedding_model,
            "embedding_loaded": self._embedder is not None,
            "reranker_model": self.settings.reranker_model,
            "reranker_enabled": self.settings.reranker_enabled,
            "reranker_loaded": self._reranker is not None,
            "reranker_error": self.reranker_error,
            "qdrant_mode": self.qdrant_mode,
        }

    def ingest(self, filename: str, data: bytes, content_type: str | None = None) -> dict[str, Any]:
        safe_name = Path(filename.replace("\\", "/")).name.strip() or "document"
        suffix = Path(safe_name).suffix.lower()
        digest = hashlib.sha256(data).hexdigest()

        with self._lock:
            with self._connect() as connection:
                existing = connection.execute(
                    "SELECT id, filename, suffix, size_bytes, chunk_count, created_at "
                    "FROM documents WHERE filename = ? AND sha256 = ?",
                    (safe_name, digest),
                ).fetchone()
                if existing:
                    return {**dict(existing), "duplicate": True}

            sections = extract_sections(safe_name, data)
            chunks = chunk_sections(sections, self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                raise ValueError("The document did not produce any searchable text chunks.")

            document_id = str(uuid.uuid4())
            chunk_ids = [str(uuid.uuid4()) for _ in chunks]
            vectors = list(self.embedder.embed([chunk.text for chunk in chunks]))
            if len(vectors) != len(chunks):
                raise RuntimeError("The embedding model returned an unexpected number of vectors.")

            points = [
                models.PointStruct(
                    id=chunk_ids[index],
                    vector=vector.tolist(),
                    payload={
                        "document_id": document_id,
                        "chunk_id": chunk_ids[index],
                        "filename": safe_name,
                        "locator": chunk.locator,
                        "content": chunk.text,
                    },
                )
                for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
            ]
            self.qdrant.upsert(
                collection_name=self.settings.qdrant_collection,
                points=points,
                wait=True,
            )

            created_at = datetime.now(UTC).isoformat()
            upload_path = self.settings.data_dir / "uploads" / f"{document_id}{suffix}"
            try:
                upload_path.write_bytes(data)
                with self._connect() as connection:
                    connection.execute(
                        "INSERT INTO documents(id, filename, sha256, suffix, size_bytes, chunk_count, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (document_id, safe_name, digest, suffix, len(data), len(chunks), created_at),
                    )
                    connection.executemany(
                        "INSERT INTO chunks(id, document_id, chunk_index, locator, content) VALUES (?, ?, ?, ?, ?)",
                        [
                            (chunk_ids[i], document_id, chunk.index, chunk.locator, chunk.text)
                            for i, chunk in enumerate(chunks)
                        ],
                    )
                    connection.executemany(
                        "INSERT INTO chunks_fts(chunk_id, document_id, filename, locator, content) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [
                            (chunk_ids[i], document_id, safe_name, chunk.locator, chunk.text)
                            for i, chunk in enumerate(chunks)
                        ],
                    )
            except Exception:
                try:
                    self.qdrant.delete(
                        collection_name=self.settings.qdrant_collection,
                        points_selector=models.PointIdsList(points=chunk_ids),
                        wait=True,
                    )
                finally:
                    upload_path.unlink(missing_ok=True)
                raise

            return {
                "id": document_id,
                "filename": safe_name,
                "suffix": suffix,
                "size_bytes": len(data),
                "chunk_count": len(chunks),
                "created_at": created_at,
                "duplicate": False,
            }

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT id, suffix FROM documents WHERE id = ?", (document_id,)
                ).fetchone()
                if row is None:
                    return False
                chunk_ids = [
                    item[0]
                    for item in connection.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
                ]
            if chunk_ids:
                self.qdrant.delete(
                    collection_name=self.settings.qdrant_collection,
                    points_selector=models.PointIdsList(points=chunk_ids),
                    wait=True,
                )
            with self._connect() as connection:
                connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
                connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            upload_path = self.settings.data_dir / "uploads" / f"{document_id}{row['suffix']}"
            upload_path.unlink(missing_ok=True)
            return True

    def reindex_all(self) -> dict[str, int]:
        """Rebuild vector points from stored chunks into the configured collection."""
        with self._lock:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT c.id, c.document_id, d.filename, c.locator, c.content "
                    "FROM chunks c JOIN documents d ON d.id = c.document_id "
                    "ORDER BY d.created_at, c.chunk_index"
                ).fetchall()

            batch_size = 128
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                vectors = list(self.embedder.embed([row["content"] for row in batch]))
                points = [
                    models.PointStruct(
                        id=row["id"],
                        vector=vector.tolist(),
                        payload={
                            "document_id": row["document_id"],
                            "chunk_id": row["id"],
                            "filename": row["filename"],
                            "locator": row["locator"],
                            "content": row["content"],
                        },
                    )
                    for row, vector in zip(batch, vectors, strict=True)
                ]
                self.qdrant.upsert(
                    collection_name=self.settings.qdrant_collection,
                    points=points,
                    wait=True,
                )
            return {"documents": len({row["document_id"] for row in rows}), "chunks": len(rows)}

    def _lexical_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        terms = [
            term for term in dict.fromkeys(_TOKEN_RE.findall(query.lower()))
            if term not in _STOPWORDS
        ][:32]
        if not terms:
            return []
        match_query = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT chunk_id, document_id, filename, locator, content, "
                    "bm25(chunks_fts, 0, 0, 1, 0, 5) AS rank "
                    "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                    (match_query, limit),
                ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.OperationalError:
            log.exception("FTS lexical retrieval failed")
            return []

    def retrieve(self, query: str, top_k: int) -> list[dict[str, Any]]:
        with self._lock:
            candidate_limit = min(max(top_k * 6, 24), 60)
            query_vector = list(self.embedder.query_embed(query))[0].tolist()
            dense_points = self.qdrant.query_points(
                collection_name=self.settings.qdrant_collection,
                query=query_vector,
                limit=candidate_limit,
                with_payload=True,
            ).points
            lexical_rows = self._lexical_search(query, candidate_limit)

            merged: dict[str, dict[str, Any]] = {}
            for rank, point in enumerate(dense_points, start=1):
                payload = point.payload or {}
                chunk_id = str(payload.get("chunk_id", point.id))
                merged[chunk_id] = {
                    "id": chunk_id,
                    "document_id": payload.get("document_id"),
                    "filename": payload.get("filename", "Unknown document"),
                    "locator": payload.get("locator", "Document"),
                    "content": payload.get("content", ""),
                    "dense_score": float(point.score),
                    "dense_rank": rank,
                    "lexical_rank": None,
                }

            for rank, row in enumerate(lexical_rows, start=1):
                candidate = merged.setdefault(
                    str(row["chunk_id"]),
                    {
                        "id": str(row["chunk_id"]),
                        "document_id": row["document_id"],
                        "filename": row["filename"],
                        "locator": row["locator"],
                        "content": row["content"],
                        "dense_score": None,
                        "dense_rank": None,
                    },
                )
                candidate["lexical_rank"] = rank
                candidate["bm25_score"] = -float(row["rank"])

            for candidate in merged.values():
                dense_rank = candidate.get("dense_rank")
                lexical_rank = candidate.get("lexical_rank")
                candidate["hybrid_score"] = (
                    (1 / (60 + dense_rank) if dense_rank else 0)
                    + (1 / (60 + lexical_rank) if lexical_rank else 0)
                )

            candidates = sorted(merged.values(), key=lambda item: item["hybrid_score"], reverse=True)[:candidate_limit]
            if self.settings.reranker_enabled and candidates and self.reranker_error is None:
                try:
                    scores = list(self.reranker.rerank(query, [item["content"] for item in candidates]))
                    if len(scores) == len(candidates):
                        for candidate, score in zip(candidates, scores, strict=True):
                            candidate["rerank_score"] = float(score)
                        candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
                        self.reranker_error = None
                except Exception as exc:
                    self.reranker_error = str(exc)
                    log.warning("Cross-encoder reranking failed; using hybrid ranks: %s", exc)
            return candidates[:top_k]

    def close(self) -> None:
        self.qdrant.close()
