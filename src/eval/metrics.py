"""Retrieval metrics (spec Section 7).

Headline at k=5, secondary at k=10, where k is the number of chunks entering
the prompt.

Every metric here is defined against the ``sufficient`` rule via the resolver,
never by reimplementing the hit test -- one definition, used by every arm.

Unanswerable items are excluded from every retrieval metric (spec Section 6).
They are scored only on abstention, which is an answer-quality metric. Letting
them in would mean an arm that retrieves nothing scores perfectly on them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.eval.dataset import EvalItem
from src.eval.resolver import Resolution, resolve
from src.ingest.chunker import Chunk


def recall_at_k(resolution: Resolution) -> float:
    """1.0 if the item's evidence requirement is met within k, else 0.0.

    Binary per item, averaged across items -- not a fraction of spans found.
    An item needing three passages that retrieved two has not been answered.
    """
    return 1.0 if resolution.satisfied else 0.0


def reciprocal_rank(resolution: Resolution) -> float:
    """1/rank of the first gold chunk, 0 if absent."""
    rank = resolution.first_hit_rank
    return 1.0 / rank if rank else 0.0


def precision_at_k(resolution: Resolution, k: int) -> float:
    """Share of the k retrieved chunks that hit a gold span."""
    if k <= 0:
        return 0.0
    return len(resolution.hit_ranks) / k


def ndcg_at_k(resolution: Resolution, k: int) -> float:
    """nDCG with gold spans graded 1 (spec Section 7).

    Gain is per distinct GOLD SPAN at the rank that first covered it, not per
    retrieved chunk. Chunks overlap by 200 characters, so two adjacent chunks
    can both hit one span; crediting both would let overlap inflate the score.

    The ideal ranking places every gold span in the top positions, so the
    denominator sums 1/log2(i+1) over the number of spans (capped at k).
    """
    if resolution.n_spans == 0:
        return 0.0

    dcg = sum(1.0 / math.log2(rank + 1) for rank in resolution.span_ranks.values() if rank <= k)
    ideal_n = min(resolution.n_spans, k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass(frozen=True)
class ItemScores:
    """Per-item metric values, kept so the bootstrap can resample them."""

    item_id: str
    recall: float
    mrr: float
    precision: float
    ndcg: float


def score_item(
    retrieved: list[Chunk],
    item: EvalItem,
    k: int,
    threshold: float = 0.5,
) -> ItemScores:
    resolution = resolve(retrieved, item, threshold=threshold, k=k)
    return ItemScores(
        item_id=item.id,
        recall=recall_at_k(resolution),
        mrr=reciprocal_rank(resolution),
        precision=precision_at_k(resolution, k),
        ndcg=ndcg_at_k(resolution, k),
    )


def score_items(
    retrieved_by_item: dict[str, list[Chunk]],
    items: list[EvalItem],
    k: int,
    threshold: float = 0.5,
) -> list[ItemScores]:
    """Score every item scored for retrieval, in eval-set order."""
    return [
        score_item(retrieved_by_item.get(item.id, []), item, k, threshold)
        for item in items
        if item.scored_for_retrieval
    ]


def aggregate(scores: list[ItemScores]) -> dict[str, float]:
    """Mean of each metric across items."""
    if not scores:
        return {"recall": 0.0, "mrr": 0.0, "precision": 0.0, "ndcg": 0.0, "n": 0}
    n = len(scores)
    return {
        "recall": sum(s.recall for s in scores) / n,
        "mrr": sum(s.mrr for s in scores) / n,
        "precision": sum(s.precision for s in scores) / n,
        "ndcg": sum(s.ndcg for s in scores) / n,
        "n": n,
    }
