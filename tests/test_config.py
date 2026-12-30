"""Config-layer tests.

These exist because the rules they check are the ones most easily broken by an
absent-minded edit months from now: a model id quietly swapped for a -latest
alias, a temperature nudged off zero, an arm that varies something other than
the retrieval path. Each of those would silently invalidate every number in the
README, so each gets a test.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import (
    REPO_ROOT,
    ArmConfig,
    EmbeddingConfig,
    GeminiConfig,
    LatencyBudget,
    load_arm,
    load_base,
    load_resolved,
)

ARM_FILES = [
    "configs/arms/a_dense.yaml",
    "configs/arms/b_bm25.yaml",
    "configs/arms/c_fusion.yaml",
    "configs/arms/d_fusion_rerank.yaml",
    "configs/arms/e_dense_rerank.yaml",
]


def test_base_config_loads():
    base = load_base()
    assert base.eval.k_primary == 5
    assert base.eval.k_secondary == 10


@pytest.mark.parametrize("arm_path", ARM_FILES)
def test_every_arm_loads(arm_path):
    arm = load_arm(arm_path)
    assert arm.name


@pytest.mark.parametrize("arm_path", ARM_FILES)
def test_every_arm_retrieves_at_least_k_secondary(arm_path):
    """A shallower candidate pool than k_secondary would make the secondary
    metric column silently incomplete rather than loudly wrong."""
    base = load_base()
    arm = load_arm(arm_path)
    assert arm.candidate_depth >= base.eval.k_secondary


def test_all_five_ladder_arms_are_present():
    names = {load_arm(p).name for p in ARM_FILES}
    assert names == {
        "A_dense",
        "B_bm25",
        "C_fusion",
        "D_fusion_rerank",
        "E_dense_rerank",
    }


def test_d_and_e_differ_only_in_fusion():
    """Section 9: E isolates whether fusion matters once reranking exists. That
    reading only holds if nothing else differs between the two arms."""
    d = load_arm("configs/arms/d_fusion_rerank.yaml")
    e = load_arm("configs/arms/e_dense_rerank.yaml")
    assert d.candidate_depth == e.candidate_depth
    assert d.rerank == e.rerank is True
    assert (d.use_sparse, d.fusion) == (True, "rrf")
    assert (e.use_sparse, e.fusion) == (False, "none")


# --- config hashing ------------------------------------------------------


def test_config_hash_is_stable_across_loads():
    a = load_resolved("configs/arms/a_dense.yaml").config_hash()
    b = load_resolved("configs/arms/a_dense.yaml").config_hash()
    assert a == b


def test_config_hash_differs_between_arms():
    hashes = {load_resolved(p).config_hash() for p in ARM_FILES}
    assert len(hashes) == len(ARM_FILES), "two arms collide to one run directory"


def test_config_hash_tracks_base_changes():
    """Changing anything held fixed must change the hash, so a run artifact
    produced under different settings cannot land in the same directory."""
    cfg = load_resolved("configs/arms/a_dense.yaml")
    before = cfg.config_hash()
    bumped_eval = cfg.base.eval.model_copy(update={"k_primary": 7})
    mutated = cfg.model_copy(update={"base": cfg.base.model_copy(update={"eval": bumped_eval})})
    assert mutated.config_hash() != before


# --- guard rails ---------------------------------------------------------


@pytest.mark.parametrize("bad_id", ["gemini-flash-latest", "gemini-2.5-flash-latest"])
def test_floating_model_alias_is_rejected(bad_id):
    with pytest.raises(ValidationError, match="floating alias"):
        GeminiConfig(model_id=bad_id)


def test_nonzero_temperature_is_rejected():
    with pytest.raises(ValidationError, match="temperature must be 0"):
        GeminiConfig(model_id="gemini-2.5-flash", temperature=0.7)


@pytest.mark.parametrize("bad_rev", ["main", "master", "latest", "abc"])
def test_unpinned_embedding_revision_is_rejected(bad_rev):
    with pytest.raises(ValidationError):
        EmbeddingConfig(revision=bad_rev)


def test_configured_models_are_pinned_to_commit_hashes():
    base = load_base()
    for rev in (base.embedding.revision, base.reranker.revision):
        assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)


def test_arm_that_retrieves_nothing_is_rejected():
    with pytest.raises(ValidationError, match="retrieves nothing"):
        ArmConfig(name="x", description="", use_dense=False, use_sparse=False)


def test_fusion_without_both_retrievers_is_rejected():
    with pytest.raises(ValidationError, match="does not use both retrievers"):
        ArmConfig(name="x", description="", use_dense=True, use_sparse=False, fusion="rrf")


def test_both_retrievers_without_fusion_is_rejected():
    with pytest.raises(ValidationError, match="no fusion strategy"):
        ArmConfig(name="x", description="", use_dense=True, use_sparse=True, fusion="none")


def test_latency_budget_must_fit_its_total():
    with pytest.raises(ValidationError, match="over the"):
        LatencyBudget(
            p95_total_ms=1000,
            p95_retrieval_ms=300,
            p95_rerank_ms=700,
            p95_generation_ms=4000,
        )


def test_configured_latency_budget_matches_the_agreed_target():
    assert load_base().latency.p95_total_ms == 5000


def test_typos_in_config_are_errors_not_silent_defaults():
    with pytest.raises(ValidationError):
        ArmConfig(name="x", description="", reranking=True)  # note: not `rerank`


def test_repo_root_points_at_the_repo():
    assert (REPO_ROOT / "pyproject.toml").exists()
