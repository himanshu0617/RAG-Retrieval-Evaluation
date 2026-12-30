"""Cross-encoder reranking.

A bi-encoder scores a query and a passage independently and compares the two
vectors; a cross-encoder reads both at once and scores the pair directly. The
second is far more accurate and far more expensive, which is why it can only
run over a shortlist -- hence the candidate pool.

Two things about this stage are measured rather than assumed:

*Truncation.* ``ms-marco-MiniLM`` was trained on passages of roughly 100
tokens and its input window is 512. The chunks here run to about 450 tokens,
so a long chunk whose answer sits near the end can have that answer cut off
before the model ever sees it. ``max_length`` is therefore a pinned, hashed
config value and a legitimate dev-split tuning knob, not a library default
left to chance.

*Cost.* Reranking is the dominant latency in any arm that uses it, so the
stage is timed separately and reported separately. An arm that buys a small
recall gain for a large latency cost is a finding, not a failure, but it can
only be reported if the two numbers are kept apart.
"""

from __future__ import annotations

import time

from src.config import RerankerConfig
from src.index.store import ScoredChunk
from src.logging_setup import get_logger
from src.retrieve.base import Retriever

log = get_logger(__name__)


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, pinned to an exact revision."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        self._model = None  # loaded lazily; importing torch is slow

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info(
                "loading_reranker",
                model_id=self.config.model_id,
                revision=self.config.revision[:12],
                device=self.config.device,
                max_length=self.config.max_length,
            )
            self._model = CrossEncoder(
                self.config.model_id,
                revision=self.config.revision,
                device=self.config.device,
                max_length=self.config.max_length,
            )
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance logits, one per text, in the order given.

        These are raw logits on an unbounded scale -- strongly relevant pairs
        land around +4, irrelevant ones around -11. They are not similarities
        and not probabilities, and nothing downstream may compare them against
        another arm's scores.
        """
        if not texts:
            return []
        raw = self.model.predict(
            [(query, t) for t in texts],
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )
        return [float(x) for x in raw]


class RerankingRetriever:
    """Arms D and E: a base retriever's candidate pool, reordered.

    The base retriever supplies the pool and the cross-encoder reorders it.
    Recall at the pool depth is an upper bound this stage can never exceed --
    reranking only reorders, it never recovers a chunk the pool missed -- so
    the pool ceiling is worth reporting alongside the reranked result.
    """

    name = "rerank"

    def __init__(
        self,
        base: Retriever,
        reranker: CrossEncoderReranker,
        candidate_depth: int,
    ) -> None:
        self.base = base
        self.reranker = reranker
        self.candidate_depth = candidate_depth
        self._timings: dict[str, float] = {}

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        depth = max(self.candidate_depth, k)

        started = time.perf_counter()
        pool = self.base.retrieve(query, depth)
        retrieval_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        scores = self.reranker.score(query, [s.chunk.text for s in pool])
        rescored = [
            ScoredChunk(chunk=s.chunk, score=score) for s, score in zip(pool, scores, strict=True)
        ]
        # Same determinism argument as BM25 and RRF: float logits tie rarely
        # but not never, and the fallback must not be input order.
        rescored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        rerank_ms = (time.perf_counter() - started) * 1000.0

        self._timings = {"retrieval": retrieval_ms, "rerank": rerank_ms}
        return rescored[:k]

    def pop_stage_timings(self) -> dict[str, float]:
        """Per-stage cost of the most recent ``retrieve`` call.

        Read by the runner so the artifact can separate pool construction from
        reranking. Cleared on read, so a stale reading can never be recorded
        against an item whose retrieval did not produce one.
        """
        timings, self._timings = self._timings, {}
        return timings
