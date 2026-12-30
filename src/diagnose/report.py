"""Label-free corpus diagnostics (spec Section 12).

The measured results in this repo do not transfer to anyone else's documents:
metrics need labels, and labels need a human. What CAN transfer is a set of
cheap signals that predict whether the treatment is worth their time, so every
number here is computable with no gold spans and no ground truth.

The report ends in a recommendation sentence. That sentence is the product --
the numbers above it exist to justify it.

Reference-free relevance is included because the spec asks for it, and is
labelled a proxy everywhere it appears. A cross-encoder scoring its own
retrieval is not a measurement of correctness; it is a measurement of how
confident one model is about another's output, and treating it as a metric is
exactly the substitution this project exists to argue against.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.index.sparse import content_tokens
from src.ingest.chunker import Chunk

# Thresholds that turn numbers into a recommendation. Stated here rather than
# buried in prose so a reader can disagree with them explicitly.
HIGH_DUPLICATE_DENSITY = 0.15
LOW_VOCAB_OVERLAP = 0.15
HIGH_DISAGREEMENT = 0.30


@dataclass
class Diagnosis:
    chunks: dict[str, Any] = field(default_factory=dict)
    duplicates: dict[str, Any] = field(default_factory=dict)
    vocabulary: dict[str, Any] = field(default_factory=dict)
    disagreement: dict[str, Any] = field(default_factory=dict)
    latency: dict[str, Any] = field(default_factory=dict)
    proxy_relevance: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunks": self.chunks,
            "near_duplicates": self.duplicates,
            "vocabulary_overlap": self.vocabulary,
            "arm_disagreement": self.disagreement,
            "latency": self.latency,
            "proxy_relevance": self.proxy_relevance,
            "recommendation": self.recommendation,
        }


def chunk_stats(chunks: list[Chunk]) -> dict[str, Any]:
    """Is their chunking sane at all?"""
    if not chunks:
        return {"count": 0}
    lengths = sorted(len(c.text) for c in chunks)
    n = len(lengths)
    return {
        "count": n,
        "documents": len({c.doc_id for c in chunks}),
        "chars_min": lengths[0],
        "chars_p50": lengths[n // 2],
        "chars_p95": lengths[min(n - 1, int(0.95 * n))],
        "chars_max": lengths[-1],
        "chars_mean": round(statistics.mean(lengths), 1),
    }


def near_duplicate_density(
    vectors: np.ndarray, threshold: float = 0.95, sample: int = 500, seed: int = 0
) -> dict[str, Any]:
    """Fraction of sampled chunks having a near-identical neighbour.

    Predicts whether reranking earns its cost: when many chunks say nearly the
    same thing, a bi-encoder cannot choose between them on similarity alone and
    a cross-encoder's finer discrimination has something to do. On a corpus of
    distinct passages it has little to add.
    """
    n = len(vectors)
    if n < 2:
        return {"sampled": n, "density": 0.0, "threshold": threshold}

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(sample, n), replace=False)
    sims = vectors[idx] @ vectors.T
    # Remove each row's self-match before taking the max.
    sims[np.arange(len(idx)), idx] = -1.0
    best = sims.max(axis=1)
    return {
        "sampled": int(len(idx)),
        "threshold": threshold,
        "density": round(float((best >= threshold).mean()), 4),
        "mean_nearest": round(float(best.mean()), 4),
    }


def vocabulary_overlap(queries: list[str], retrieved: list[list[Chunk]]) -> dict[str, Any]:
    """How much of each query's wording appears in what was retrieved for it.

    Predicts whether hybrid beats dense. High overlap means a lexical matcher
    has strong signal and BM25 will contribute; low overlap means the queries
    and the corpus use different words for the same things, which is the case
    dense retrieval exists to cover and where BM25 adds least.
    """
    scores = []
    for q, chunks in zip(queries, retrieved, strict=True):
        qt = content_tokens(q)
        if not qt or not chunks:
            continue
        doc = set().union(*(content_tokens(c.text) for c in chunks))
        scores.append(len(qt & doc) / len(qt))
    if not scores:
        return {"queries": 0, "mean_overlap": 0.0}
    return {
        "queries": len(scores),
        "mean_overlap": round(statistics.mean(scores), 4),
        "median_overlap": round(statistics.median(scores), 4),
    }


def arm_disagreement(
    baseline: list[list[Chunk]], treatment: list[list[Chunk]], k: int = 5
) -> dict[str, Any]:
    """How often the two arms return different top-k sets.

    Near-total agreement means the treatment cannot be helping: whatever it
    costs, it is returning the baseline's results. This is the cheapest
    possible check that an ablation is worth running at all.
    """
    changed, jaccards = 0, []
    for b, t in zip(baseline, treatment, strict=True):
        bs = {c.chunk_id for c in b[:k]}
        ts = {c.chunk_id for c in t[:k]}
        if bs != ts:
            changed += 1
        union = bs | ts
        jaccards.append(len(bs & ts) / len(union) if union else 1.0)
    n = len(jaccards)
    return {
        "queries": n,
        "k": k,
        "changed_fraction": round(changed / n, 4) if n else 0.0,
        "mean_jaccard": round(statistics.mean(jaccards), 4) if n else 1.0,
    }


def proxy_relevance(scores: list[float]) -> dict[str, Any]:
    """Cross-encoder scores for each query's own top hit.

    NOT a metric. This is one model's opinion of another model's output, with
    no ground truth anywhere in it. It is reported because Section 12 asks for
    it, and is labelled a proxy wherever it appears.
    """
    if not scores:
        return {"queries": 0, "note": "PROXY, NOT A METRIC"}
    return {
        "queries": len(scores),
        "mean_top1_score": round(statistics.mean(scores), 4),
        "median_top1_score": round(statistics.median(scores), 4),
        "note": (
            "PROXY, NOT A METRIC: a cross-encoder scoring retrieval it helped "
            "produce. No ground truth is involved. Do not quote as accuracy."
        ),
    }


def recommend(d: Diagnosis) -> str:
    """The sentence the whole report exists to produce."""
    dup = d.duplicates.get("density", 0.0)
    vocab = d.vocabulary.get("mean_overlap", 0.0)
    disagree = d.disagreement.get("changed_fraction", 0.0)

    dup_hi = dup >= HIGH_DUPLICATE_DENSITY
    vocab_lo = vocab < LOW_VOCAB_OVERLAP
    moves = disagree >= HIGH_DISAGREEMENT

    if not moves:
        return (
            f"The treatment changes only {disagree:.0%} of top-{d.disagreement.get('k', 5)} "
            "results on this corpus, so it cannot be helping much whatever it costs -- "
            "do not adopt hybrid retrieval or reranking here without measuring first."
        )

    parts = []
    parts.append(
        f"{'high' if dup_hi else 'low'} near-duplicate density ({dup:.0%})"
    )
    parts.append(
        f"{'low' if vocab_lo else 'high'} query-document vocabulary overlap ({vocab:.0%})"
    )

    if dup_hi and not vocab_lo:
        verdict = "hybrid retrieval and reranking are both likely to help"
    elif dup_hi:
        verdict = "reranking is likely to help; hybrid retrieval less so"
    elif not vocab_lo:
        verdict = "hybrid retrieval is likely to help; reranking may not earn its cost"
    else:
        verdict = "neither hybrid retrieval nor reranking has an obvious opening"

    return (
        f"{' and '.join(parts)}, and the treatment moves {disagree:.0%} of results -- "
        f"{verdict} on this corpus; run `eval` with labelled questions to confirm."
    )
