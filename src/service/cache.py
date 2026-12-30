"""Semantic cache for query responses.

A false cache hit is the worst failure this service can produce: it returns a
confident, well-cited answer to a question nobody asked, and every downstream
signal -- citations, timings, the abstention flag -- looks perfectly healthy
while doing it. There is no error to catch and nothing in a log to notice.

So this module is written to be measured rather than trusted. The lookup
threshold is a constructor argument, not a constant, precisely so
``scripts/cache_eval.py`` can sweep it and report the hit-rate/false-hit-rate
trade-off it produces. Spec Section 10 sets the bar: a false-hit rate above
~2% means the threshold is too loose regardless of how good the hit rate looks.

Exact-match caching would be safe and nearly useless -- real users rephrase.
The entire value of a semantic cache is catching paraphrases, and that is
exactly the capability that creates the false-hit risk. The two cannot be
separated, only measured.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class CacheEntry:
    question: str
    value: Any
    vector: np.ndarray
    key: Hashable = None


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(self.hit_rate, 4),
        }


@dataclass
class Lookup:
    """The outcome of one cache probe, including the near-miss that lost.

    ``best_score`` and ``best_question`` are populated even on a miss. A cache
    that reports only hits cannot be tuned: the interesting question during a
    threshold sweep is always how close the near-misses came.
    """

    hit: bool
    value: Any = None
    best_score: float = 0.0
    best_question: str | None = None


class SemanticCache:
    """Cosine-similarity cache over query embeddings.

    Vectors are assumed L2-normalised (the embedder normalises by config), so
    a dot product is the cosine similarity. That assumption is asserted on
    insert rather than left implicit -- an unnormalised vector would silently
    inflate every similarity and push the effective threshold toward zero,
    which is the exact failure the false-hit rate exists to catch.
    """

    def __init__(
        self,
        threshold: float = 0.95,
        max_entries: int = 1024,
        key_fn: Callable[[str], Hashable] | None = None,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold
        self.max_entries = max_entries
        # Optional hard gate. Two questions may only match if their keys are
        # equal, whatever the cosine says. Measurement on this corpus showed
        # cosine similarity alone cannot do this job: a year-swapped question
        # scores HIGHER against the original than a genuine paraphrase does,
        # because swapping "2021" for "2022" moves one token while rewording a
        # sentence moves many. The classes are not merely overlapping, they
        # are inverted, so no threshold separates them. See
        # tuning/cache_probe_report.json.
        self.key_fn = key_fn
        self.stats = CacheStats()
        self._entries: list[CacheEntry] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _check_normalised(vector: np.ndarray) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(v))
        if not np.isclose(norm, 1.0, atol=1e-3):
            raise ValueError(
                f"cache vectors must be L2-normalised (got norm {norm:.4f}); an "
                "unnormalised vector inflates every similarity and quietly loosens "
                "the threshold"
            )
        return v

    def put(self, question: str, vector: np.ndarray, value: Any) -> None:
        v = self._check_normalised(vector)
        with self._lock:
            if len(self._entries) >= self.max_entries:
                # FIFO. An LRU would serve better in production, but eviction
                # policy changes which entries are present and therefore which
                # false hits are reachable; FIFO keeps the probe results
                # reproducible.
                self._entries.pop(0)
                self.stats.evictions += 1
            self._entries.append(
                CacheEntry(
                    question=question,
                    value=value,
                    vector=v,
                    key=(self.key_fn(question) if self.key_fn else None),
                )
            )

    def lookup(self, vector: np.ndarray, question: str | None = None) -> Lookup:
        v = self._check_normalised(vector)
        with self._lock:
            self.stats.lookups += 1

            candidates = self._entries
            if self.key_fn is not None:
                if question is None:
                    raise ValueError(
                        "this cache has a key_fn, so lookup needs the question text to "
                        "compute the gate key; passing only a vector would silently skip "
                        "the gate"
                    )
                key = self.key_fn(question)
                candidates = [e for e in self._entries if e.key == key]

            if not candidates:
                self.stats.misses += 1
                return Lookup(hit=False)

            matrix = np.stack([e.vector for e in candidates])
            scores = matrix @ v
            best = int(np.argmax(scores))
            best_score = float(scores[best])
            entry = candidates[best]

            if best_score >= self.threshold:
                self.stats.hits += 1
                return Lookup(
                    hit=True,
                    value=entry.value,
                    best_score=best_score,
                    best_question=entry.question,
                )

            self.stats.misses += 1
            return Lookup(hit=False, best_score=best_score, best_question=entry.question)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.stats = CacheStats()


@dataclass
class ProbePair:
    """One probe: two questions and whether the cache SHOULD treat them as one."""

    a: str
    b: str
    should_hit: bool
    kind: str
    note: str = ""


@dataclass
class ProbeResult:
    threshold: float
    paraphrase_total: int = 0
    paraphrase_hits: int = 0
    near_miss_total: int = 0
    false_hits: int = 0
    scores: dict[str, list[float]] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.paraphrase_hits / self.paraphrase_total if self.paraphrase_total else 0.0

    @property
    def false_hit_rate(self) -> float:
        return self.false_hits / self.near_miss_total if self.near_miss_total else 0.0

    @property
    def within_spec(self) -> bool:
        """Spec Section 10: above ~2% false hits the threshold is too loose,
        regardless of how good the hit rate looks."""
        return self.false_hit_rate <= 0.02

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": round(self.threshold, 4),
            "paraphrase_pairs": self.paraphrase_total,
            "paraphrase_hits": self.paraphrase_hits,
            "hit_rate": round(self.hit_rate, 4),
            "near_miss_pairs": self.near_miss_total,
            "false_hits": self.false_hits,
            "false_hit_rate": round(self.false_hit_rate, 4),
            "within_spec": self.within_spec,
        }


def evaluate_threshold(
    pairs: list[ProbePair],
    vectors: dict[str, np.ndarray],
    threshold: float,
    key_fn: Callable[[str], Hashable] | None = None,
) -> ProbeResult:
    """Score the probe set at one threshold.

    Each pair is evaluated against a cache holding only its own partner, so
    one pair can never be rescued or broken by an unrelated entry. That
    isolation is what makes the false-hit rate a property of the threshold
    rather than of the order the probes happened to run in.
    """
    result = ProbeResult(threshold=threshold)
    result.scores = {"paraphrase": [], "near_miss": []}

    for pair in pairs:
        cache = SemanticCache(threshold=threshold, key_fn=key_fn)
        cache.put(pair.a, vectors[pair.a], value={"question": pair.a})
        outcome = cache.lookup(vectors[pair.b], question=pair.b)

        if pair.should_hit:
            result.paraphrase_total += 1
            result.paraphrase_hits += int(outcome.hit)
            result.scores["paraphrase"].append(round(outcome.best_score, 4))
        else:
            result.near_miss_total += 1
            result.false_hits += int(outcome.hit)
            result.scores["near_miss"].append(round(outcome.best_score, 4))

    return result


def make_scope_key(
    carriers: dict[str, list[str]],
    year_re: str = r"\b(20\d{2})\b",
) -> Callable[[str], Hashable]:
    """Build a gate key extractor over the entities that decide the answer.

    On a corpus of N carriers x M fiscal years, the year and the company are
    what make two similarly-worded questions have different answers. Gating on
    them converts the cache's hardest case -- "same question, different year"
    -- from a similarity judgement, which measurement showed is impossible
    here, into an exact comparison, which is trivial.

    A question naming no year and no carrier yields an empty key. Those group
    together and are still separated by cosine similarity, so the gate narrows
    the cache without disabling it.
    """
    pattern = re.compile(year_re)
    lowered = {key: [n.lower() for n in names] for key, names in carriers.items()}

    def key_fn(question: str) -> Hashable:
        low = question.lower()
        years = frozenset(pattern.findall(question))
        found = frozenset(k for k, names in lowered.items() if any(n in low for n in names))
        return (years, found)

    return key_fn
