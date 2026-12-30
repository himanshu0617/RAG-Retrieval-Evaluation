"""Retriever protocol.

Every arm of the ladder is a Retriever. Keeping the surface this narrow --
query in, ranked ScoredChunks out -- is what makes the spec's rule that only
the retrieval path varies between arms enforceable in code: the runner cannot
accidentally hand one arm a different k or a different chunker, because it has
no way to pass them.
"""

from __future__ import annotations

from typing import Protocol

from src.index.dense import DenseEmbedder
from src.index.store import ScoredChunk, VectorStore


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """Return the top k chunks, ranked best first."""
        ...


class DenseRetriever:
    """Arm A: dense similarity over local embeddings."""

    name = "dense"

    def __init__(self, embedder: DenseEmbedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.store.search(self.embedder.encode_query(query), k)
