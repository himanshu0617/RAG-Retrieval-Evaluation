"""M9 cache tests.

The cache's job is to be measured, so most of these tests are about the
measurement being trustworthy rather than the cache being fast: an unnormalised
vector that silently loosens the threshold, a near-miss pair rescued by an
unrelated entry, a false-hit rate computed over the wrong denominator.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.service.cache import (
    ProbePair,
    SemanticCache,
    evaluate_threshold,
)


def unit(*components: float) -> np.ndarray:
    v = np.array(components, dtype=np.float32)
    return v / np.linalg.norm(v)


def at_angle(degrees: float) -> np.ndarray:
    """A unit vector whose cosine against unit(1, 0) is cos(degrees)."""
    r = math.radians(degrees)
    return np.array([math.cos(r), math.sin(r)], dtype=np.float32)


# ------------------------------------------------------------ basic lookup


def test_exact_match_hits():
    cache = SemanticCache(threshold=0.9)
    cache.put("q", unit(1, 0), value="answer")
    out = cache.lookup(unit(1, 0))
    assert out.hit
    assert out.value == "answer"
    assert out.best_score == pytest.approx(1.0)


def test_empty_cache_misses_without_error():
    out = SemanticCache().lookup(unit(1, 0))
    assert not out.hit
    assert out.best_score == 0.0


def test_score_just_below_threshold_misses():
    cache = SemanticCache(threshold=0.95)
    # cos(20 deg) = 0.9397, below 0.95
    cache.put("q", unit(1, 0), value="a")
    out = cache.lookup(at_angle(20))
    assert not out.hit
    assert out.best_score == pytest.approx(math.cos(math.radians(20)), abs=1e-4)


def test_threshold_is_inclusive():
    cache = SemanticCache(threshold=1.0)
    cache.put("q", unit(1, 0), value="a")
    assert cache.lookup(unit(1, 0)).hit


def test_miss_still_reports_the_closest_entry():
    """A sweep needs to know how close the near-misses came, not just that
    they missed."""
    cache = SemanticCache(threshold=0.99)
    cache.put("fuel cost 2021", unit(1, 0), value="a")
    out = cache.lookup(at_angle(30))
    assert not out.hit
    assert out.best_question == "fuel cost 2021"
    assert out.best_score > 0.8


def test_best_match_wins_not_first_inserted():
    cache = SemanticCache(threshold=0.5)
    cache.put("far", at_angle(60), value="far")
    cache.put("near", at_angle(5), value="near")
    assert cache.lookup(unit(1, 0)).value == "near"


# --------------------------------------------------- normalisation guard


def test_unnormalised_vector_is_rejected_on_insert():
    """An unnormalised vector inflates every similarity and quietly loosens
    the threshold -- the exact failure the false-hit rate exists to catch."""
    cache = SemanticCache()
    with pytest.raises(ValueError, match="normalised"):
        cache.put("q", np.array([3.0, 4.0], dtype=np.float32), value="a")


def test_unnormalised_vector_is_rejected_on_lookup():
    cache = SemanticCache()
    with pytest.raises(ValueError, match="normalised"):
        cache.lookup(np.array([0.1, 0.1], dtype=np.float32))


def test_invalid_threshold_rejected():
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="threshold"):
            SemanticCache(threshold=bad)


# ------------------------------------------------------------- eviction


def test_fifo_eviction_at_capacity():
    cache = SemanticCache(threshold=0.99, max_entries=2)
    cache.put("first", unit(1, 0), value=1)
    cache.put("second", unit(0, 1), value=2)
    cache.put("third", at_angle(45), value=3)
    assert len(cache) == 2
    assert cache.stats.evictions == 1
    # "first" was evicted, so an exact probe for it now misses.
    assert not cache.lookup(unit(1, 0)).hit


def test_stats_track_hits_and_misses():
    cache = SemanticCache(threshold=0.99)
    cache.put("q", unit(1, 0), value="a")
    cache.lookup(unit(1, 0))
    cache.lookup(unit(0, 1))
    assert cache.stats.lookups == 2
    assert cache.stats.hits == 1
    assert cache.stats.misses == 1
    assert cache.stats.hit_rate == pytest.approx(0.5)


# -------------------------------------------------------- probe scoring


def _probe_vectors():
    return {
        "para_a": unit(1, 0),
        "para_b": at_angle(5),     # cos = 0.996, a true paraphrase
        "near_a": unit(1, 0),
        "near_b": at_angle(15),    # cos = 0.966, close but different answer
    }


def test_paraphrase_hit_and_near_miss_avoided_at_a_good_threshold():
    pairs = [
        ProbePair(a="para_a", b="para_b", should_hit=True, kind="paraphrase"),
        ProbePair(a="near_a", b="near_b", should_hit=False, kind="year_swap"),
    ]
    # 0.98 sits between cos(15deg)=0.966 and cos(5deg)=0.996.
    r = evaluate_threshold(pairs, _probe_vectors(), 0.98)
    assert r.hit_rate == 1.0
    assert r.false_hit_rate == 0.0
    assert r.within_spec


def test_loose_threshold_produces_false_hits_and_fails_spec():
    pairs = [
        ProbePair(a="near_a", b="near_b", should_hit=False, kind="year_swap"),
    ]
    r = evaluate_threshold(pairs, _probe_vectors(), 0.90)
    assert r.false_hits == 1
    assert r.false_hit_rate == 1.0
    assert not r.within_spec


def test_two_percent_is_the_spec_boundary():
    """Section 10: above ~2% the threshold is too loose regardless of hit rate."""
    pairs = [
        ProbePair(a=f"n{i}", b=f"m{i}", should_hit=False, kind="year_swap")
        for i in range(100)
    ]
    vectors = {}
    for i in range(100):
        vectors[f"n{i}"] = unit(1, 0)
        # First two pairs are near-identical (will false-hit), rest are far.
        vectors[f"m{i}"] = at_angle(1) if i < 2 else at_angle(80)
    r = evaluate_threshold(pairs, vectors, 0.99)
    assert r.false_hits == 2
    assert r.false_hit_rate == pytest.approx(0.02)
    assert r.within_spec  # exactly 2% is inside the bar

    vectors["m2"] = at_angle(1)
    r2 = evaluate_threshold(pairs, vectors, 0.99)
    assert r2.false_hit_rate == pytest.approx(0.03)
    assert not r2.within_spec


def test_each_pair_is_scored_in_isolation():
    """A near-miss must not be rescued, nor a paraphrase broken, by an
    unrelated cache entry -- otherwise the rate depends on probe order."""
    pairs = [
        ProbePair(a="near_a", b="near_b", should_hit=False, kind="year_swap"),
        ProbePair(a="para_a", b="para_b", should_hit=True, kind="paraphrase"),
    ]
    vectors = _probe_vectors()
    forward = evaluate_threshold(pairs, vectors, 0.98)
    backward = evaluate_threshold(list(reversed(pairs)), vectors, 0.98)
    assert forward.as_dict() == backward.as_dict()
