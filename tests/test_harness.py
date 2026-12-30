"""M3 harness tests: artifacts, eval-set schema, store scoring, runner wiring.

Fast by construction -- the embedder and store are faked, so nothing here loads
a model or touches Chroma. The real end-to-end run is exercised by
``scripts/run_arm.py`` and its artifact is committed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.config import load_resolved
from src.eval.artifact import (
    REQUIRED_FILES,
    RunArtifact,
    StageTimer,
    percentile,
    validate_artifact,
)
from src.eval.dataset import EvalItem, GoldSpan, Split, load_eval_set, select
from src.eval.runner import build_retriever
from src.index.sparse import SparseRetriever
from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk
from src.retrieve.base import DenseRetriever
from src.retrieve.rerank import RerankingRetriever

# --- percentiles ---------------------------------------------------------


def test_percentile_is_nearest_rank_not_interpolated():
    """An interpolated p95 over ~70 questions reports a latency no request
    actually experienced. Nearest-rank always names a real observation."""
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 100) == 100.0


def test_percentile_handles_single_and_empty():
    assert percentile([], 95) == 0.0
    assert percentile([7.0], 95) == 7.0


def test_percentile_result_is_always_an_observed_value():
    values = [1.0, 2.0, 100.0]
    assert percentile(values, 95) in values


# --- stage timing --------------------------------------------------------


def test_stage_timer_summarises_per_stage():
    t = StageTimer()
    for ms in (10.0, 20.0, 30.0, 40.0):
        t.record("retrieval", ms)
    t.record("rerank", 5.0)

    summary = t.summary()
    assert summary["retrieval"]["count"] == 4
    assert summary["retrieval"]["p50_ms"] == 20.0
    assert summary["retrieval"]["max_ms"] == 40.0
    assert summary["rerank"]["count"] == 1


def test_stage_timer_is_empty_before_use():
    assert StageTimer().summary() == {}


# --- run artifacts -------------------------------------------------------


@pytest.fixture
def cfg():
    return load_resolved("configs/arms/a_dense.yaml")


def test_artifact_writes_every_required_file(tmp_path, cfg):
    from src.config import REPO_ROOT

    with RunArtifact(tmp_path, cfg, REPO_ROOT) as art:
        art.write_config()
        art.write_versions()
        art.write_corpus_manifest_sha()
        art.write_evalset(REPO_ROOT / "evalset/dummy_smoke_v0.jsonl", None, 5)
        art.append_item({"item_id": "q-1", "retrieved": []})
        art.write_metrics({"status": "not_implemented"})
        art.write_timing(StageTimer())

    assert validate_artifact(art.dir) == []
    for name in REQUIRED_FILES:
        assert (art.dir / name).exists()


def test_artifact_directory_name_carries_arm_and_config_hash(tmp_path, cfg):
    from src.config import REPO_ROOT

    with RunArtifact(tmp_path, cfg, REPO_ROOT) as art:
        pass
    assert cfg.arm.name in art.dir.name
    assert cfg.config_hash() in art.dir.name


def test_validate_artifact_reports_missing_and_empty(tmp_path):
    (tmp_path / "metrics.json").write_text("")
    problems = validate_artifact(tmp_path)
    assert any("metrics.json: empty" in p for p in problems)
    assert any("versions.json: missing" in p for p in problems)


def test_versions_records_pinned_model_revisions(tmp_path, cfg):
    from src.config import REPO_ROOT

    with RunArtifact(tmp_path, cfg, REPO_ROOT) as art:
        art.write_versions()
    payload = json.loads((art.dir / "versions.json").read_text())
    assert payload["models"]["embedding"]["revision"] == cfg.base.embedding.revision
    assert payload["models"]["embedding"]["device"] == "cpu"


def test_per_item_lines_are_valid_json(tmp_path, cfg):
    from src.config import REPO_ROOT

    with RunArtifact(tmp_path, cfg, REPO_ROOT) as art:
        art.append_item({"item_id": "q-1", "retrieved": [{"rank": 1}]})
        art.append_item({"item_id": "q-2", "retrieved": []})

    lines = (art.dir / "per_item.jsonl").read_text().strip().splitlines()
    assert [json.loads(ln)["item_id"] for ln in lines] == ["q-1", "q-2"]


# --- eval set schema -----------------------------------------------------


def _item(**over):
    payload = {
        "id": "q-1",
        "question": "How long are audit records kept?",
        "type": "lookup",
        "answer": "Seven years.",
        "gold_spans": [{"doc_id": "d", "start": 10, "end": 50}],
        "eval_set_version": "1.0",
    }
    payload.update(over)
    return EvalItem(**payload)


def test_unanswerable_item_may_not_carry_gold_spans():
    with pytest.raises(ValueError, match="unanswerable item carries gold spans"):
        _item(type="unanswerable")


def test_answerable_item_without_spans_is_a_labelling_bug():
    """Silently allowing this would drop the item from recall rather than fail."""
    with pytest.raises(ValueError, match="labelling bug"):
        _item(gold_spans=[])


def test_unanswerable_items_are_excluded_from_retrieval_metrics():
    item = _item(type="unanswerable", gold_spans=[], answer="Not answerable.")
    assert item.is_answerable is False
    assert item.scored_for_retrieval is False


def test_inverted_gold_span_is_rejected():
    with pytest.raises(ValueError):
        GoldSpan(doc_id="d", start=50, end=10)


def test_split_must_be_disjoint():
    with pytest.raises(ValueError, match="dev and test overlap"):
        Split(eval_set_version="1.0", dev=["q-1", "q-2"], test=["q-2"])


def test_split_selects_the_right_items():
    items = [_item(id=f"q-{i}") for i in range(4)]
    split = Split(eval_set_version="1.0", dev=["q-0", "q-1"], test=["q-2", "q-3"])
    assert [i.id for i in select(items, split, "dev")] == ["q-0", "q-1"]
    assert [i.id for i in select(items, split, "test")] == ["q-2", "q-3"]
    assert len(select(items, split, "all")) == 4


def test_duplicate_item_ids_are_rejected(tmp_path):
    path = tmp_path / "dupes.jsonl"
    line = _item().model_dump_json()
    path.write_text(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="duplicate item ids"):
        load_eval_set(path)


def test_committed_dummy_eval_set_loads_and_is_well_formed():
    from src.config import REPO_ROOT

    items = load_eval_set(REPO_ROOT / "evalset/dummy_smoke_v0.jsonl")
    assert len(items) == 5
    assert sum(i.scored_for_retrieval for i in items) == 4
    assert any(i.type == "unanswerable" for i in items)


# --- store scoring -------------------------------------------------------


def _chunk(cid="d::00000", start=0, end=10, text="0123456789"):
    return Chunk(chunk_id=cid, doc_id="d", start=start, end=end, text=text)


def test_scored_chunk_carries_similarity_not_distance():
    """Chroma returns cosine DISTANCE. If that leaked upward unconverted, every
    ranking in the project would be silently inverted."""
    s = ScoredChunk(chunk=_chunk(), score=1.0 - 0.2045)
    assert s.score == pytest.approx(0.7955, abs=1e-4)


def test_upsert_rejects_mismatched_embedding_count():
    from pathlib import Path

    from src.config import StoreConfig
    from src.index.store import ChromaStore

    store = ChromaStore(StoreConfig(), Path("/tmp"))
    with pytest.raises(ValueError, match="2 chunks but 1 embeddings"):
        store.upsert([_chunk(), _chunk(cid="d::00001")], np.zeros((1, 4), dtype=np.float32))


# --- retriever wiring ----------------------------------------------------


class FakeEmbedder:
    def encode_query(self, query: str):
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeStore:
    def __init__(self):
        self.calls = []

    def search(self, embedding, k):
        self.calls.append(k)
        return [ScoredChunk(chunk=_chunk(cid=f"d::{i:05d}"), score=1.0 - i / 10) for i in range(k)]

    def count(self):
        return 100


def test_dense_retriever_requests_exactly_k_and_preserves_order():
    store = FakeStore()
    results = DenseRetriever(FakeEmbedder(), store).retrieve("a question", 7)
    assert store.calls == [7]
    assert len(results) == 7
    assert results == sorted(results, key=lambda s: -s.score)


def _fake_chunks(n: int = 20) -> list[Chunk]:
    chunks, pos = [], 0
    for i in range(n):
        text = f"chunk {i} fuel cost"
        chunks.append(
            Chunk(chunk_id=f"d::{i:05d}", doc_id="d", start=pos, end=pos + len(text), text=text)
        )
        pos += len(text) + 1
    return chunks


# The shape each arm config must produce. An arm that built the wrong tree
# would still run and still write a plausible artifact -- it would simply be
# measuring a different arm than its name claims, which is the single most
# damaging thing that can go wrong in an ablation ladder.
ARM_SHAPES = [
    ("configs/arms/a_dense.yaml", "DenseRetriever", False),
    ("configs/arms/b_bm25.yaml", "SparseRetriever", False),
    ("configs/arms/c_fusion.yaml", "FusionRetriever", False),
    ("configs/arms/d_fusion_rerank.yaml", "FusionRetriever", True),
    ("configs/arms/e_dense_rerank.yaml", "DenseRetriever", True),
]


@pytest.mark.parametrize(("arm_path", "base_type", "reranked"), ARM_SHAPES)
def test_each_arm_builds_exactly_the_path_its_config_describes(arm_path, base_type, reranked):
    cfg = load_resolved(arm_path)
    built = build_retriever(cfg, FakeEmbedder(), FakeStore(), _fake_chunks())

    if reranked:
        assert isinstance(built, RerankingRetriever), f"{arm_path} should rerank"
        inner = built.base
    else:
        assert not isinstance(built, RerankingRetriever), f"{arm_path} must not rerank"
        inner = built

    assert type(inner).__name__ == base_type


def test_fusion_arms_wire_both_retrievers_the_right_way_round():
    """Dense and sparse swapped would still fuse, and still look reasonable."""
    cfg = load_resolved("configs/arms/c_fusion.yaml")
    fused = build_retriever(cfg, FakeEmbedder(), FakeStore(), _fake_chunks())
    assert isinstance(fused.dense, DenseRetriever)
    assert isinstance(fused.sparse, SparseRetriever)
    assert fused.rrf_k == cfg.arm.rrf_k


def test_sparse_arm_without_chunks_raises_rather_than_returning_dense():
    """BM25 needs chunks. Falling back to dense would mislabel the arm."""
    cfg = load_resolved("configs/arms/b_bm25.yaml")
    with pytest.raises(ValueError, match="BM25"):
        build_retriever(cfg, FakeEmbedder(), FakeStore(), chunks=None)


def test_rerank_arms_inherit_candidate_depth_from_the_arm_config():
    cfg = load_resolved("configs/arms/d_fusion_rerank.yaml")
    built = build_retriever(cfg, FakeEmbedder(), FakeStore(), _fake_chunks())
    assert built.candidate_depth == cfg.arm.candidate_depth == 50


def test_dense_arm_builds_a_dense_retriever():
    cfg = load_resolved("configs/arms/a_dense.yaml")
    assert isinstance(build_retriever(cfg, FakeEmbedder(), FakeStore()), DenseRetriever)
