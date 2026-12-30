"""Gold span <-> retrieved chunk resolution.

Spec Section 6 states the rule once, and every arm must use this one
implementation:

    A retrieved chunk counts as a hit for a gold span if their character ranges
    overlap by at least 50% of the gold span's length, or if the chunk fully
    contains the span.

Two details decide what the numbers mean:

* The threshold is a fraction of the GOLD SPAN, not of the chunk. Gold spans
  are sentence-level and chunks are ~1800 characters, so a chunk-relative
  threshold would make almost every hit impossible -- a 60-character sentence
  can never cover 50% of an 1800-character chunk.
* ``sufficient`` decides what counts as answering the item. "all" requires
  every span to be hit; "any" requires one. Scoring a multi-span item under
  the wrong rule silently reports a different number.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.eval.dataset import EvalItem, GoldSpan
from src.ingest.chunker import Chunk


def overlap_chars(chunk: Chunk, span: GoldSpan) -> int:
    """Characters shared between a chunk and a gold span, 0 if different docs."""
    if chunk.doc_id != span.doc_id:
        return 0
    return max(0, min(chunk.end, span.end) - max(chunk.start, span.start))


def is_hit(chunk: Chunk, span: GoldSpan, threshold: float = 0.5) -> bool:
    """Does this chunk count as retrieving this gold span?"""
    if chunk.doc_id != span.doc_id:
        return False
    if chunk.start <= span.start and chunk.end >= span.end:
        return True  # full containment, regardless of threshold
    shared = overlap_chars(chunk, span)
    return shared > 0 and shared >= threshold * span.length


@dataclass(frozen=True)
class Resolution:
    """Which gold spans a ranked list covered, and where."""

    # span index -> 1-based rank of the first chunk hitting it
    span_ranks: dict[int, int]
    # 1-based ranks of chunks that hit at least one gold span
    hit_ranks: list[int]
    n_spans: int
    sufficient: str

    @property
    def satisfied(self) -> bool:
        """Is the item's evidence requirement met?"""
        if self.n_spans == 0:
            return False
        if self.sufficient == "all":
            return len(self.span_ranks) == self.n_spans
        return len(self.span_ranks) >= 1

    @property
    def first_hit_rank(self) -> int | None:
        """Rank of the first chunk hitting any gold span, for MRR."""
        return min(self.hit_ranks) if self.hit_ranks else None

    @property
    def satisfying_rank(self) -> int | None:
        """Rank at which the item becomes answerable.

        For ``sufficient="all"`` this is the rank of the LAST required span --
        the item is not answerable until every span has appeared. Using the
        first hit instead would credit a multi-passage item for retrieving one
        of three needed passages.
        """
        if not self.satisfied:
            return None
        if self.sufficient == "all":
            return max(self.span_ranks.values())
        return min(self.span_ranks.values())


def resolve(
    retrieved: list[Chunk],
    item: EvalItem,
    threshold: float = 0.5,
    k: int | None = None,
) -> Resolution:
    """Resolve a ranked list against one item's gold spans."""
    ranked = retrieved[:k] if k is not None else retrieved

    span_ranks: dict[int, int] = {}
    hit_ranks: list[int] = []

    for rank, chunk in enumerate(ranked, start=1):
        chunk_hit = False
        for span_index, span in enumerate(item.gold_spans):
            if is_hit(chunk, span, threshold):
                chunk_hit = True
                # Keep the FIRST rank that covered this span.
                span_ranks.setdefault(span_index, rank)
        if chunk_hit:
            hit_ranks.append(rank)

    return Resolution(
        span_ranks=span_ranks,
        hit_ranks=hit_ranks,
        n_spans=len(item.gold_spans),
        sufficient=item.sufficient,
    )
