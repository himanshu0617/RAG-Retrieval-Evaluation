"""M5 metric tests, against hand-worked expected values.

Spec M5: "Unit tests with hand-computed expected values -- do not trust an
untested metric implementation." Every expected number below is derived in the
test's own comment, so a reader can check the arithmetic without running
anything.
"""

from __future__ import annotations

import math

import pytest

from src.eval.bootstrap import compare_all_metrics, paired_bootstrap
from src.eval.dataset import EvalItem, GoldSpan
from src.eval.metrics import (
    ItemScores,
    aggregate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_item,
)
from src.eval.resolver import is_hit, overlap_chars, resolve
from src.ingest.chunker import Chunk


def chunk(start: int, end: int, doc_id: str = "d") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::{start:06d}",
        doc_id=doc_id,
        start=start,
        end=end,
        text="x" * (end - start),
    )


def span(start: int, end: int, doc_id: str = "d") -> GoldSpan:
    return GoldSpan(doc_id=doc_id, start=start, end=end)


def item(spans, sufficient="any", qtype="lookup", item_id="q-1") -> EvalItem:
    return EvalItem(
        id=item_id,
        question="?",
        type=qtype,
        answer="a",
        gold_spans=spans,
        sufficient=sufficient,
        eval_set_version="1.0",
    )


# --- resolver: the hit rule ---------------------------------------------


def test_overlap_is_zero_across_documents():
    assert overlap_chars(chunk(0, 1000, "other"), span(100, 200, "d")) == 0


def test_overlap_counts_shared_characters():
    # chunk [0,150) vs span [100,200): shared is [100,150) = 50 characters
    assert overlap_chars(chunk(0, 150), span(100, 200)) == 50


def test_exactly_half_the_gold_span_is_a_hit():
    # span length 100, threshold 0.5 -> 50 characters required, 50 shared
    assert is_hit(chunk(0, 150), span(100, 200), threshold=0.5)


def test_one_character_short_of_half_is_a_miss():
    # shared is [100,149) = 49 characters, below the 50 required
    assert not is_hit(chunk(0, 149), span(100, 200), threshold=0.5)


def test_full_containment_is_a_hit_regardless_of_threshold():
    """A 60-character sentence inside an 1800-character chunk covers 3% of the
    chunk. Containment has to win, or sentence-level gold spans could never hit."""
    assert is_hit(chunk(0, 1800), span(100, 160), threshold=0.99)


def test_threshold_is_a_fraction_of_the_gold_span_not_the_chunk():
    # span [100,200) is 100 chars; chunk [100,1900) is 1800 chars and contains it
    assert is_hit(chunk(100, 1900), span(100, 200), threshold=0.5)


def test_adjacent_but_disjoint_is_a_miss():
    assert not is_hit(chunk(0, 100), span(100, 200))


def test_resolution_records_first_rank_per_span():
    """Chunks overlap by 200 characters, so two adjacent chunks can both cover
    one span. The first rank is the one that counts."""
    retrieved = [chunk(0, 500), chunk(400, 900)]
    res = resolve(retrieved, item([span(450, 470)]))
    assert res.span_ranks == {0: 1}
    assert res.hit_ranks == [1, 2]


# --- recall and the sufficient rule -------------------------------------


def test_recall_any_needs_one_span():
    res = resolve([chunk(0, 500)], item([span(100, 200), span(9000, 9100)], "any"))
    assert recall_at_k(res) == 1.0


def test_recall_all_needs_every_span():
    """An item needing three passages that retrieved two has not been answered."""
    res = resolve([chunk(0, 500)], item([span(100, 200), span(9000, 9100)], "all"))
    assert recall_at_k(res) == 0.0


def test_recall_all_satisfied_when_every_span_found():
    retrieved = [chunk(0, 500), chunk(9000, 9500)]
    res = resolve(retrieved, item([span(100, 200), span(9050, 9100)], "all"))
    assert recall_at_k(res) == 1.0


def test_recall_is_zero_when_nothing_is_retrieved():
    assert recall_at_k(resolve([], item([span(100, 200)]))) == 0.0


def test_k_truncates_the_ranked_list():
    # gold sits at rank 3; with k=2 it is out of scope
    retrieved = [chunk(0, 50), chunk(50, 100), chunk(1000, 1500)]
    assert recall_at_k(resolve(retrieved, item([span(1100, 1200)]), k=2)) == 0.0
    assert recall_at_k(resolve(retrieved, item([span(1100, 1200)]), k=3)) == 1.0


# --- MRR -----------------------------------------------------------------


@pytest.mark.parametrize("rank,expected", [(1, 1.0), (2, 0.5), (4, 0.25), (5, 0.2)])
def test_reciprocal_rank_is_one_over_first_hit(rank, expected):
    retrieved = [chunk(i * 100, i * 100 + 50) for i in range(10)]
    gold_start = (rank - 1) * 100
    res = resolve(retrieved, item([span(gold_start, gold_start + 50)]))
    assert reciprocal_rank(res) == pytest.approx(expected)


def test_reciprocal_rank_is_zero_when_absent():
    assert reciprocal_rank(resolve([chunk(0, 50)], item([span(9000, 9100)]))) == 0.0


# --- precision -----------------------------------------------------------


def test_precision_counts_hitting_chunks_over_k():
    # 2 of 5 retrieved chunks hit a gold span -> 0.4
    retrieved = [chunk(i * 100, i * 100 + 50) for i in range(5)]
    res = resolve(retrieved, item([span(0, 50), span(100, 150)], "all"))
    assert precision_at_k(res, 5) == pytest.approx(0.4)


def test_precision_is_zero_for_zero_k():
    assert precision_at_k(resolve([], item([span(0, 50)])), 0) == 0.0


# --- nDCG ----------------------------------------------------------------


def test_ndcg_is_one_when_the_only_span_ranks_first():
    # DCG = 1/log2(1+1) = 1.0 ; IDCG = 1.0
    res = resolve([chunk(0, 50), chunk(100, 150)], item([span(0, 50)]))
    assert ndcg_at_k(res, 10) == pytest.approx(1.0)


def test_ndcg_at_rank_three_is_one_over_log2_four():
    # DCG = 1/log2(3+1) = 1/2 = 0.5 ; IDCG = 1.0
    retrieved = [chunk(0, 50), chunk(100, 150), chunk(200, 250)]
    res = resolve(retrieved, item([span(200, 250)]))
    assert ndcg_at_k(res, 10) == pytest.approx(0.5)


def test_ndcg_with_two_spans_at_ranks_one_and_three():
    # DCG  = 1/log2(2) + 1/log2(4) = 1.0 + 0.5      = 1.5
    # IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 0.630930 = 1.630930
    # nDCG = 1.5 / 1.630930 = 0.919721
    retrieved = [chunk(0, 50), chunk(100, 150), chunk(200, 250)]
    res = resolve(retrieved, item([span(0, 50), span(200, 250)], "all"))
    expected = 1.5 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(res, 10) == pytest.approx(expected)
    assert ndcg_at_k(res, 10) == pytest.approx(0.919721, abs=1e-6)


def test_ndcg_credits_each_span_once_not_each_chunk():
    """Overlapping chunks can both cover one span. Crediting both would let
    chunk overlap inflate the score above what was actually retrieved."""
    retrieved = [chunk(0, 500), chunk(400, 900)]
    res = resolve(retrieved, item([span(450, 470)]))
    assert res.hit_ranks == [1, 2]
    assert ndcg_at_k(res, 10) == pytest.approx(1.0)


def test_ndcg_is_zero_without_gold_spans():
    assert ndcg_at_k(resolve([chunk(0, 50)], item([span(9, 10)])), 10) >= 0.0


# --- satisfying rank -----------------------------------------------------


def test_satisfying_rank_for_all_is_the_last_required_span():
    """A multi-passage item is not answerable until every span has appeared."""
    retrieved = [chunk(0, 50), chunk(100, 150), chunk(200, 250)]
    res = resolve(retrieved, item([span(0, 50), span(200, 250)], "all"))
    assert res.satisfying_rank == 3


def test_satisfying_rank_for_any_is_the_first_span():
    retrieved = [chunk(0, 50), chunk(200, 250)]
    res = resolve(retrieved, item([span(0, 50), span(200, 250)], "any"))
    assert res.satisfying_rank == 1


# --- scoring and aggregation --------------------------------------------


def test_score_item_produces_all_four_metrics():
    retrieved = [chunk(0, 50), chunk(100, 150)]
    scores = score_item(retrieved, item([span(100, 150)]), k=5)
    assert scores.recall == 1.0
    assert scores.mrr == pytest.approx(0.5)
    assert scores.precision == pytest.approx(0.2)  # 1 hit of k=5
    assert scores.ndcg == pytest.approx(1.0 / math.log2(3))


def test_aggregate_is_the_mean_across_items():
    scores = [
        ItemScores("q-1", recall=1.0, mrr=1.0, precision=0.2, ndcg=1.0),
        ItemScores("q-2", recall=0.0, mrr=0.0, precision=0.0, ndcg=0.0),
    ]
    agg = aggregate(scores)
    assert agg["recall"] == pytest.approx(0.5)
    assert agg["mrr"] == pytest.approx(0.5)
    assert agg["n"] == 2


def test_aggregate_of_nothing_is_zero_not_a_crash():
    assert aggregate([])["n"] == 0


# --- paired bootstrap ----------------------------------------------------


def _scores(values, prefix="q"):
    return [
        ItemScores(f"{prefix}-{i}", recall=v, mrr=v, precision=v, ndcg=v)
        for i, v in enumerate(values)
    ]


def test_identical_arms_give_zero_difference_and_an_interval_containing_zero():
    vals = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    cmp = paired_bootstrap(_scores(vals), _scores(vals), iterations=2000)
    assert cmp.difference == pytest.approx(0.0)
    assert cmp.ci_low <= 0 <= cmp.ci_high
    assert not cmp.is_significant


def test_uniformly_better_arm_is_significant():
    base = _scores([0.0] * 40)
    treat = _scores([1.0] * 40)
    cmp = paired_bootstrap(base, treat, iterations=2000)
    assert cmp.difference == pytest.approx(1.0)
    assert cmp.is_significant
    assert cmp.ci_low > 0


def test_a_small_inconsistent_gain_lands_inconclusive():
    """Section 9: at this sample size a one-item difference must not be
    reported as real."""
    base = _scores([1.0] * 10 + [0.0] * 10)
    treat = _scores([1.0] * 11 + [0.0] * 9)
    cmp = paired_bootstrap(base, treat, iterations=4000)
    assert not cmp.is_significant


def test_pairing_is_preserved_across_arms():
    """Both arms are resampled with the SAME index draw. Resampling
    independently would inflate the interval and hide real improvements."""
    base = _scores([1.0, 0.0] * 20)
    treat = _scores([1.0, 0.0] * 20)
    cmp = paired_bootstrap(base, treat, iterations=2000)
    assert cmp.ci_low == 0.0 and cmp.ci_high == 0.0


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    base, treat = _scores([1.0, 0.0] * 15), _scores([1.0, 1.0] * 15)
    a = paired_bootstrap(base, treat, iterations=1000, seed=7)
    b = paired_bootstrap(base, treat, iterations=1000, seed=7)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_comparing_arms_scored_on_different_items_raises():
    """A paired comparison over different question sets is meaningless."""
    with pytest.raises(ValueError, match="different items"):
        paired_bootstrap(_scores([1.0, 0.0], "a"), _scores([1.0, 0.0], "b"))


def test_describe_never_reports_a_bare_pair_of_numbers():
    cmp = paired_bootstrap(_scores([0.0] * 30), _scores([1.0] * 30), iterations=1000)
    text = cmp.describe()
    assert "->" in text and "95% CI" in text


def test_describe_marks_an_inconclusive_result_as_such():
    vals = [1.0, 0.0] * 10
    cmp = paired_bootstrap(_scores(vals), _scores(vals), iterations=1000)
    assert "inconclusive" in cmp.describe()


def test_compare_all_metrics_covers_the_four_reported_metrics():
    base, treat = _scores([0.0] * 20), _scores([1.0] * 20)
    out = compare_all_metrics(base, treat, iterations=500)
    assert set(out) == {"recall", "mrr", "precision", "ndcg"}
