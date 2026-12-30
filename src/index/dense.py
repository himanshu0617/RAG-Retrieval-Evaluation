"""Local dense embeddings.

Local and pinned by revision, per spec Section 3: retrieval is the thing under
test, so it must be reproducible by anyone with no API key and no credit
balance. Only generation and judging need the network.

bge asks for an asymmetric encoding -- queries carry an instruction prefix,
passages are embedded bare. Getting this backwards, or applying the prefix to
both sides, degrades retrieval quietly rather than loudly, so the two paths are
separate methods here rather than a boolean argument.
"""

from __future__ import annotations

import numpy as np

from src.config import EmbeddingConfig
from src.logging_setup import get_logger

log = get_logger(__name__)


class DenseEmbedder:
    """sentence-transformers wrapper, pinned to an exact model revision."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self._model = None  # loaded lazily; importing torch is slow

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info(
                "loading_embedding_model",
                model_id=self.config.model_id,
                revision=self.config.revision[:12],
                device=self.config.device,
            )
            self._model = SentenceTransformer(
                self.config.model_id,
                revision=self.config.revision,
                device=self.config.device,
            )
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed corpus chunks. No prefix -- bge embeds passages bare."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._encode(texts, show_progress)

    def encode_queries(self, queries: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed questions. The bge instruction prefix belongs on this side only."""
        if not queries:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prefixed = [f"{self.config.query_prefix}{q}" for q in queries]
        return self._encode(prefixed, show_progress)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_queries([query])[0]
