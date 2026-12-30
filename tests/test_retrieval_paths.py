"""M6 retrieval-path tests: fusion and reranking, with hand-worked values.

The arithmetic for every RRF expectation is written out in the test, so the
numbers can be checked without running anything. The rest of the file is about
two failure modes that produce plausible-looking results rather than errors:
an arm that silently runs as a different arm, and a ranking whose order depends
on dict insertion or sort stability rather than on the data.
"""

from __future__ import annotations

import pytest

from src.config import REPO_ROOT, ArmConfig
from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk
from src.retrieve.fusion import FusionRetriever, rrf_fuse
from src.retrieve.rerank import RerankingRetriever


def chunk(cid: str, text: str = "body") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", start=0, end=len(text), text=text)


def ranked(*cids: str) -> list[ScoredChunk]:
    # Descending placeholder scores: RRF must ignore them entirely.
    return [ScoredChunk(chunk=chunk(c), score=1.0 - i) for i, c in enumerate(cids)]


class FakeRetriever:
    """Returns a fixed ranking, and records the depth it was asked for."""

    name = "fake"

    def __init__(self, *cids: str) -> None:
        self.cids = list(cids)
        self.asked_for: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_for.append(k)
        return ranked(*self.cids[:k])


# ---------------------------------------------------------------- rrf_fuse


def test_rrf_scores_match_hand_computation():
    # rrf_k = 60. "b" is rank 2 in the dense list and rank 1 in the sparse one:
    #   1/62 + 1/61 = 0.016129 + 0.016393 = 0.032522
    # "a" is rank 1 dense only:            1/61 = 0.016393
    # "c" is rank 3 dense, rank 2 sparse:  1/63 + 1/62 = 0.015873 + 0.016129
    #                                                  = 0.032002
    fused = rrf_fuse([ranked("a", "b", "c"), ranked("b", "c")], rrf_k=60)

    by_id = {s.chunk.chunk_id: s.score for s in fused}
    assert by_id["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert by_id["a"] == pytest.approx(1 / 61)
    # b beats c beats a -- appearing in both lists outweighs ranking first in one.
    assert [s.chunk.chunk_id for s in fused] == ["b", "c", "a"]


def test_rrf_ignores_input_scores():
    """Fusion is by rank. A retriever with huge scores must not win on that."""
    huge = [ScoredChunk(chunk=chunk("x"), score=10_000.0)]
    tiny = [ScoredChunk(chunk=chunk("y"), score=0.0001)]
    fused = rrf_fuse([huge, tiny], rrf_k=60)
    # Both are rank 1 in their own list, so both score 1/61 and the tie-break
    # decides -- not the 8-orders-of-magnitude score gap.
    assert [s.score for s in fused] == pytest.approx([1 / 61, 1 / 61])
    assert [s.chunk.chunk_id for s in fused] == ["x", "y"]


def test_rrf_tie_break_is_chunk_id_not_insertion_order():
    """Same ranks, opposite argument order: the output must not move."""
    a, b = ranked("zebra"), ranked("apple")
    assert [s.chunk.chunk_id for s in rrf_fuse([a, b], 60)] == ["apple", "zebra"]
    assert [s.chunk.chunk_id for s in rrf_fuse([b, a], 60)] == ["apple", "zebra"]


def test_small_rrf_k_favours_the_top_of_each_list():
    """The knob does what its docstring claims, in the direction claimed.

    "top" is rank 1 in one list only; "second" is rank 2 in that list and rank
    1 in the other. Appearing twice wins either way, so the order is not the
    interesting part -- the margin is.

        rrf_k=1:    second = 1/3 + 1/2      = 0.8333
                    top    = 1/2            = 0.5      ratio 1.67
        rrf_k=1000: second = 1/1002 + 1/1001 = 0.001997
                    top    = 1/1001          = 0.000999 ratio 2.00

    As rrf_k grows the rank differences wash out and the ratio approaches 2.0,
    the pure "in two lists vs one" limit. So a *small* rrf_k is what lets
    ranking first in a single list count for something.
    """
    lists = [ranked("top", "second"), ranked("second", "other")]
    small = {s.chunk.chunk_id: s.score for s in rrf_fuse(lists, 1)}
    large = {s.chunk.chunk_id: s.score for s in rrf_fuse(lists, 1000)}
    assert small["second"] / small["top"] < large["second"] / large["top"]
    assert large["second"] / large["top"] == pytest.approx(2.0, abs=1e-3)


def test_rrf_rejects_non_positive_k():
    # rrf_k = 0 would divide by zero at rank 0; negatives invert the ranking.
    with pytest.raises(ValueError, match="positive"):
        rrf_fuse([ranked("a")], rrf_k=0)


# --------------------------------------------------------- FusionRetriever


def test_fusion_draws_equal_depth_from_both_retrievers():
    dense, sparse = FakeRetriever("a", "b", "c"), FakeRetriever("d", "e", "f")
    FusionRetriever(dense, sparse).retrieve("q", 3)
    assert dense.asked_for == sparse.asked_for == [3]


def test_pool_depth_decouples_fusion_input_from_output_size():
    dense = FakeRetriever(*[f"d{i}" for i in range(50)])
    sparse = FakeRetriever(*[f"s{i}" for i in range(50)])
    got = FusionRetriever(dense, sparse, pool_depth=20).retrieve("q", 5)
    assert dense.asked_for == sparse.asked_for == [20]
    assert len(got) == 5  # deep pool in, shallow result out


def test_pool_depth_never_shrinks_below_the_requested_k():
    """Asking for more results than the pool holds must not truncate silently."""
    dense = FakeRetriever(*[f"d{i}" for i in range(50)])
    sparse = FakeRetriever(*[f"s{i}" for i in range(50)])
    FusionRetriever(dense, sparse, pool_depth=5).retrieve("q", 30)
    assert dense.asked_for == [30]


# ------------------------------------------------------ RerankingRetriever


class FakeReranker:
    """Scores by a lookup table, so the expected order is explicit."""

    def __init__(self, table: dict[str, float]) -> None:
        self.table = table
        self.calls: list[list[str]] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append(list(texts))
        return [self.table[t] for t in texts]


class PoolRetriever:
    """Yields chunks whose text equals their id, so FakeReranker can look them up."""

    name = "pool"

    def __init__(self, *cids: str, base_score: float = 1.0) -> None:
        self.cids = list(cids)
        self.asked_for: list[int] = []
        self.base_score = base_score

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_for.append(k)
        return [ScoredChunk(chunk=chunk(c, c), score=self.base_score) for c in self.cids[:k]]


def test_rerank_reorders_the_pool():
    # The pool ranks a > b > c; the cross-encoder disagrees completely.
    pool = PoolRetriever("a", "b", "c")
    r = RerankingRetriever(pool, FakeReranker({"a": -5.0, "b": 9.0, "c": 1.0}), 3)
    assert [s.chunk.chunk_id for s in r.retrieve("q", 3)] == ["b", "c", "a"]


def test_rerank_scores_replace_base_scores():
    """The returned score must be the cross-encoder logit, not the pool's score."""
    r = RerankingRetriever(PoolRetriever("a", base_score=0.93), FakeReranker({"a": -4.25}), 1)
    assert r.retrieve("q", 1)[0].score == -4.25


def test_rerank_draws_the_candidate_depth_not_k():
    """The point of the stage: score many, return few."""
    pool = PoolRetriever(*[f"c{i}" for i in range(50)])
    table = {f"c{i}": float(i) for i in range(50)}
    got = RerankingRetriever(pool, FakeReranker(table), 50).retrieve("q", 5)
    assert pool.asked_for == [50]
    assert len(got) == 5
    # Highest logits first: c49 down to c45.
    assert [s.chunk.chunk_id for s in got] == ["c49", "c48", "c47", "c46", "c45"]


def test_rerank_scores_every_pooled_chunk_exactly_once():
    """A pool item skipped by the scorer would keep its stale rank silently."""
    pool = PoolRetriever(*[f"c{i}" for i in range(12)])
    reranker = FakeReranker({f"c{i}": float(i) for i in range(12)})
    RerankingRetriever(pool, reranker, 12).retrieve("q", 3)
    assert reranker.calls == [[f"c{i}" for i in range(12)]]


def test_rerank_tie_break_is_chunk_id():
    pool = PoolRetriever("zebra", "apple")
    r = RerankingRetriever(pool, FakeReranker({"zebra": 2.0, "apple": 2.0}), 2)
    assert [s.chunk.chunk_id for s in r.retrieve("q", 2)] == ["apple", "zebra"]


def test_stage_timings_are_split_and_cleared_on_read():
    r = RerankingRetriever(PoolRetriever("a"), FakeReranker({"a": 1.0}), 1)
    r.retrieve("q", 1)
    timings = r.pop_stage_timings()
    assert set(timings) == {"retrieval", "rerank"}
    assert all(v >= 0.0 for v in timings.values())
    # Cleared, so a second read cannot attribute one item's cost to another.
    assert r.pop_stage_timings() == {}


# ------------------------------------------------------------ arm coherence


def test_fusion_pool_depth_is_rejected_without_fusion():
    """A knob that would be silently ignored is a config error, not a default."""
    with pytest.raises(ValueError, match="silently ignored"):
        ArmConfig(name="x", description="d", use_dense=True, fusion_pool_depth=20)


# ------------------------------------------------- tuning may not touch test


def test_tuning_sweep_refuses_the_test_split():
    """Spec Section 2.2. A knob chosen on test contaminates every downstream
    number, and nothing about the run would look wrong afterwards."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tune", REPO_ROOT / "scripts" / "tune.py"
    )
    tune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune)

    from src.config import load_base

    base = load_base()
    for split in ("test", "all", "train"):
        with pytest.raises(tune.TestSplitRefused, match="dev only"):
            tune.load_dev_items(base, split)
