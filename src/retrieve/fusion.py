"""Reciprocal rank fusion.

RRF combines rankings by position rather than by score, which is the whole
reason it is used here: BM25 scores and cosine similarities live on
incomparable scales, and any attempt to blend them numerically needs a
normalisation step whose parameters become one more thing tuned on the test
set. RRF needs only the rank, so there is nothing to calibrate.

    score(chunk) = sum over retrievers of 1 / (rrf_k + rank)

``rrf_k`` damps the top of each list: a large value flattens the contribution
of rank 1 versus rank 10, a small one makes first place dominate. It is a dev
-only tuning knob (spec Section 9), pinned per arm in the arm config.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk
from src.logging_setup import get_logger
from src.retrieve.base import Retriever

log = get_logger(__name__)


def rrf_fuse(rankings: Sequence[Sequence[ScoredChunk]], rrf_k: int) -> list[ScoredChunk]:
    """Fuse ranked lists into one, best first.

    The returned scores are RRF scores, not similarities. They are comparable
    within a fused list and meaningless across arms, which is why no arm's
    metrics are computed from score magnitudes -- only from rank order.
    """
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, scored in enumerate(ranking, start=1):
            cid = scored.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunks[cid] = scored.chunk

    # Ties are routine: any chunk found at the same rank by both retrievers
    # collides with any other such chunk. Without the chunk_id secondary key
    # the order would depend on dict insertion order, which depends on which
    # retriever ran first -- a determinism break that would not show up until
    # someone reordered the constructor arguments.
    order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ScoredChunk(chunk=chunks[cid], score=score) for cid, score in order]


class FusionRetriever:
    """Arm C: dense and BM25 pools fused by RRF.

    ``pool_depth`` is how deep each component list runs before fusion, and is
    deliberately separable from the number of results returned. Fusing two
    top-10 lists and fusing two top-50 lists then truncating to 10 are
    different operations, and which is better is an empirical question for the
    dev split.
    """

    name = "fusion_rrf"

    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        rrf_k: int = 60,
        pool_depth: int | None = None,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.pool_depth = pool_depth

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        depth = max(self.pool_depth or k, k)
        dense_hits = self.dense.retrieve(query, depth)
        sparse_hits = self.sparse.retrieve(query, depth)
        return rrf_fuse([dense_hits, sparse_hits], self.rrf_k)[:k]
