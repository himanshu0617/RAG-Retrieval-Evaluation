"""Vector store behind one interface.

Chroma for dev, Qdrant for production (spec Section 3). The M9 parity check --
identical arm, both stores, recall@5 matching within the bootstrap interval --
is only meaningful if both sit behind the same interface and receive byte-identical
input, so the interface is defined here from the start rather than retrofitted.

Scores are cosine *similarity* in [-1, 1], higher is better, for every backend.
Chroma returns distances, so the conversion happens at the boundary: letting a
distance leak upward would silently invert every ranking.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import StoreConfig
from src.ingest.chunker import Chunk
from src.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...
    def search(self, embedding: np.ndarray, k: int) -> list[ScoredChunk]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


class ChromaStore:
    """Persistent Chroma collection over cosine distance."""

    def __init__(self, config: StoreConfig, root: Path) -> None:
        self.config = config
        self.path = root / config.path / "chroma"
        self._client = None
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            import chromadb
            from chromadb.config import Settings

            self.path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.path),
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.config.collection,
                # Embeddings are L2-normalised, so cosine is the correct space.
                # Chroma defaults to L2, which would rank differently.
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return

        # Chroma caps a single add; batch to stay well under it.
        batch = 2000
        for i in range(0, len(chunks), batch):
            window = chunks[i : i + batch]
            self.collection.upsert(
                ids=[c.chunk_id for c in window],
                embeddings=[e.tolist() for e in embeddings[i : i + batch]],
                documents=[c.text for c in window],
                metadatas=[{"doc_id": c.doc_id, "start": c.start, "end": c.end} for c in window],
            )
        log.info("upserted", count=len(chunks), collection=self.config.collection)

    def search(self, embedding: np.ndarray, k: int) -> list[ScoredChunk]:
        if self.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        out: list[ScoredChunk] = []
        for chunk_id, doc, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            out.append(
                ScoredChunk(
                    chunk=Chunk(
                        chunk_id=chunk_id,
                        doc_id=str(meta["doc_id"]),
                        start=int(meta["start"]),
                        end=int(meta["end"]),
                        text=doc,
                    ),
                    # Chroma returns cosine DISTANCE. Convert at the boundary so
                    # no caller can mistake it for a similarity.
                    score=1.0 - float(distance),
                )
            )
        return out

    def count(self) -> int:
        return int(self.collection.count())

    def reset(self) -> None:
        import chromadb
        from chromadb.config import Settings

        self.path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        try:
            client.delete_collection(self.config.collection)
        except Exception:  # noqa: BLE001 -- absent collection is the normal case
            pass
        self._client = None
        self._collection = None


class QdrantStore:
    """Qdrant collection over cosine similarity (spec M9, production target).

    Qdrant returns a cosine SIMILARITY where Chroma returns a distance, so the
    two backends disagree about what a score means at exactly the point where
    a silent sign error would reverse every ranking. Each store converts at its
    own boundary and both hand back the same thing: higher is better.

    Chunk ids are strings but Qdrant point ids must be integers or UUIDs, so
    ids are hashed to UUID5 on the way in and the original is carried in the
    payload. The mapping is deterministic, which is what lets a parity check
    compare the two stores by chunk id at all.
    """

    def __init__(self, config: StoreConfig, root: Path) -> None:
        self.config = config
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self.config.qdrant_url)
            log.info("qdrant_connected", url=self.config.qdrant_url)
        return self._client

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _ensure(self, dim: int) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.config.collection):
            return
        self.client.create_collection(
            collection_name=self.config.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(ef_construct=200),
        )

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        from qdrant_client import models

        self._ensure(int(embeddings.shape[1]))
        batch = 500
        for i in range(0, len(chunks), batch):
            window = chunks[i : i + batch]
            self.client.upsert(
                collection_name=self.config.collection,
                points=[
                    models.PointStruct(
                        id=self._point_id(c.chunk_id),
                        vector=embeddings[i + j].tolist(),
                        payload={
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "start": c.start,
                            "end": c.end,
                            "text": c.text,
                        },
                    )
                    for j, c in enumerate(window)
                ],
            )
        log.info("upserted", count=len(chunks), collection=self.config.collection, store="qdrant")

    def search(self, embedding: np.ndarray, k: int) -> list[ScoredChunk]:
        from qdrant_client import models

        if self.count() == 0:
            return []
        hits = self.client.query_points(
            collection_name=self.config.collection,
            query=np.asarray(embedding, dtype=np.float32).tolist(),
            limit=k,
            with_payload=True,
            search_params=models.SearchParams(hnsw_ef=self.config.hnsw_ef_search),
        ).points
        return [
            ScoredChunk(
                chunk=Chunk(
                    chunk_id=str(h.payload["chunk_id"]),
                    doc_id=str(h.payload["doc_id"]),
                    start=int(h.payload["start"]),
                    end=int(h.payload["end"]),
                    text=str(h.payload["text"]),
                ),
                # Already a cosine similarity; no conversion, unlike Chroma.
                score=float(h.score),
            )
            for h in hits
        ]

    def count(self) -> int:
        if not self.client.collection_exists(self.config.collection):
            return 0
        return int(self.client.count(self.config.collection).count)

    def reset(self) -> None:
        if self.client.collection_exists(self.config.collection):
            self.client.delete_collection(self.config.collection)


def build_store(config: StoreConfig, root: Path) -> VectorStore:
    from src.config import StoreKind

    if config.kind is StoreKind.chroma:
        return ChromaStore(config, root)
    if config.kind is StoreKind.qdrant:
        return QdrantStore(config, root)
    raise NotImplementedError(f"store kind {config.kind!r} is not wired up")
