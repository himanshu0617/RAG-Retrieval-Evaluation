"""Failure tagging against the Section 11 taxonomy.

``recall@5 = 0.53`` is a number. "41% of misses are version confusion" is
something a person can act on, and the spec's headline is the per-tag change
between arms rather than the aggregate delta.

Every tag here is decided from data already in the run artifact and the corpus
-- no model, no judgement call -- so the same run always produces the same
tags. ``bad_label`` is the sole exception: it is a residual, assigned when no
mechanical explanation fits, and it is a prompt for a human to look rather
than a conclusion.

Precedence matters and is deliberate. A miss can satisfy several definitions
at once, so tags are tried most-specific first and the first match wins:

  1. chunk_truncation   the label cannot be retrieved by any ranking
  2. multi_passage_shortfall  partially solved; a different problem to a total miss
  3. ranked_out         retrieval found it, ranking buried it
  4. version_confusion  right content, wrong filing
  5. distractor_win     a known near-miss outranked the gold passage
  6. vocabulary_mismatch  query and passage share almost no content words
  7. bad_label          residual

Reversing 3 and 4 would matter: most version confusions are also ranked out,
and reporting them as "ranked_out" would hide the one pattern that points at a
concrete fix (metadata filtering).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.eval.dataset import EvalItem
from src.index.sparse import content_tokens
from src.ingest.chunker import Chunk

TAGS = (
    "chunk_truncation",
    "multi_passage_shortfall",
    "ranked_out",
    "version_confusion",
    "distractor_win",
    "vocabulary_mismatch",
    "bad_label",
)

# Below this content-word overlap, the gold passage and the query are simply
# not talking in the same vocabulary, which is the case hybrid retrieval exists
# to cover.
_VOCAB_OVERLAP_FLOOR = 0.10

_DOC_ID = re.compile(r"^(?P<carrier>[a-z]+)-(?P<form>[a-z0-9]+)-fy(?P<year>\d{4})$")


@dataclass(frozen=True)
class Miss:
    item_id: str
    tag: str
    detail: str = ""


def doc_family(doc_id: str) -> str | None:
    """The carrier a doc belongs to, ignoring fiscal year."""
    m = _DOC_ID.match(doc_id)
    return m.group("carrier") if m else None


def _covered(span, chunks: list[Chunk]) -> bool:
    return any(
        c.doc_id == span.doc_id and c.start <= span.start and c.end >= span.end for c in chunks
    )


def _hits(span, retrieved: list[dict], threshold: float) -> bool:
    """Mirror of resolver.is_hit, over the artifact's plain-dict records."""
    for r in retrieved:
        if r["doc_id"] != span.doc_id:
            continue
        if r["start"] <= span.start and r["end"] >= span.end:
            return True
        shared = min(r["end"], span.end) - max(r["start"], span.start)
        if shared > 0 and shared >= threshold * (span.end - span.start):
            return True
    return False


def tag_miss(
    item: EvalItem,
    retrieved: list[dict],
    k: int,
    chunks: list[Chunk],
    threshold: float,
    gold_text: str = "",
) -> Miss:
    """Explain why ``item`` was missed at rank k. Assumes it WAS missed."""
    top_k, pool = retrieved[:k], retrieved

    if any(not _covered(s, chunks) for s in item.gold_spans):
        return Miss(item.id, "chunk_truncation", "no single chunk contains the gold span")

    found = [s for s in item.gold_spans if _hits(s, top_k, threshold)]
    if item.sufficient == "all" and 0 < len(found) < len(item.gold_spans):
        return Miss(
            item.id,
            "multi_passage_shortfall",
            f"{len(found)} of {len(item.gold_spans)} required spans retrieved",
        )

    in_pool = [s for s in item.gold_spans if _hits(s, pool, threshold)]
    if in_pool and not found:
        ranks = [
            r["rank"]
            for r in pool
            if any(_hits(s, [r], threshold) for s in item.gold_spans)
        ]
        return Miss(
            item.id,
            "ranked_out",
            f"gold in pool at rank {min(ranks)} but k={k}",
        )

    gold_docs = {s.doc_id for s in item.gold_spans}
    families = {doc_family(d) for d in gold_docs}
    wrong_year = [
        r["doc_id"]
        for r in top_k
        if r["doc_id"] not in gold_docs and doc_family(r["doc_id"]) in families
    ]
    if wrong_year:
        return Miss(
            item.id,
            "version_confusion",
            f"retrieved {sorted(set(wrong_year))[:3]} instead of {sorted(gold_docs)}",
        )

    distractors = {(d.doc_id, d.start, d.end) for d in item.known_distractors}
    if distractors and any(
        (r["doc_id"], r["start"], r["end"]) in distractors for r in top_k
    ):
        return Miss(item.id, "distractor_win", "a labelled distractor ranked inside k")

    if gold_text:
        q, g = content_tokens(item.question), content_tokens(gold_text)
        if q and g:
            overlap = len(q & g) / len(q)
            if overlap < _VOCAB_OVERLAP_FLOOR:
                return Miss(
                    item.id,
                    "vocabulary_mismatch",
                    f"query/gold content-word overlap {overlap:.2f}",
                )

    return Miss(item.id, "bad_label", "no mechanical explanation; needs a human")


def tag_run(
    items: list[EvalItem],
    per_item: dict[str, dict],
    k: int,
    chunks: list[Chunk],
    threshold: float,
    gold_texts: dict[str, str] | None = None,
) -> list[Miss]:
    """Tag every miss in one run. Items that hit produce no Miss."""
    gold_texts = gold_texts or {}
    misses: list[Miss] = []
    for item in items:
        if not item.scored_for_retrieval:
            continue
        record = per_item.get(item.id)
        if record is None:
            continue
        metrics = record.get("metrics") or {}
        if metrics.get(f"recall@{k}", 0):
            continue
        misses.append(
            tag_miss(
                item,
                record.get("retrieved", []),
                k,
                chunks,
                threshold,
                gold_texts.get(item.id, ""),
            )
        )
    return misses


def counts(misses: list[Miss]) -> dict[str, int]:
    out = dict.fromkeys(TAGS, 0)
    for m in misses:
        out[m.tag] += 1
    return out
