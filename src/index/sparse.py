"""BM25 sparse retrieval.

Serves two purposes. It is arm B of the ladder, and it is the Section 8
difficulty check: if BM25 alone scores recall@5 above 0.85 on the finished eval
set, the questions are still too lexical and the set measures term overlap
rather than retrieval.

Tokenisation keeps digits. In a corpus of financial filings, "126", "2023" and
"A320" carry more discriminative signal than most words, and a tokeniser that
dropped them would cripple exactly the lookup questions BM25 should win.

Stopwords are kept for scoring -- BM25's IDF already discounts them, and
removing them changes document-length normalisation. The stopword list here is
used only by the leakage check, which is a different question: whether a
question reuses a passage's *content* words.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk
from src.logging_setup import get_logger

log = get_logger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")

# Small, explicit list. Used for the leakage check only, never for BM25 scoring.
STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for from by with
    without within into over under about as is are was were be been being do does did doing
    have has had having it its they them their we our you your he she his her i me my
    what which who whom when where why how many much long does not no nor so such
    can could may might must shall should will would
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, digits retained."""
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    """Tokens with stopwords removed, for leakage measurement."""
    return {t for t in tokenize(text) if t not in STOPWORDS}


class BM25Index:
    """In-memory BM25 over the corpus.

    Rebuilt from chunks rather than persisted: construction over ~3,900 chunks
    takes a second or two, and a persisted sparse index is one more thing that
    can silently disagree with the dense index about what chunk 00042 is.
    """

    name = "bm25"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._corpus_tokens = [tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self.chunks else None
        log.info("bm25_built", chunks=len(self.chunks))

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if not self._bm25 or not self.chunks:
            return []

        scores = self._bm25.get_scores(tokenize(query))
        # Sort by score desc, then chunk_id asc. The tie-break is not cosmetic:
        # BM25 produces exact ties routinely, and without a deterministic
        # secondary key the ranking depends on sort stability and input order,
        # which would break the determinism precondition.
        order = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(scores[i]), self.chunks[i].chunk_id),
        )[:k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(scores[i])) for i in order]

    def count(self) -> int:
        return len(self.chunks)


class SparseRetriever:
    """Arm B: BM25 only."""

    name = "bm25"

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.index.search(query, k)
