"""Determinism: the same arm run twice must produce identical metrics.

Spec Section 2.5 makes this a precondition, not a nice-to-have: "If the same
arm run twice does not produce identical metrics, stop and fix that before
running anything else." Everything downstream -- the bootstrap, the per-tag
failure analysis, every number in the README -- assumes a run is reproducible.

The retriever and store are faked so this runs in milliseconds and cannot fail
for reasons unrelated to determinism (a model download, an empty index).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import REPO_ROOT, load_resolved
from src.eval.dataset import load_eval_set
from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk


class FixedRetriever:
    """Returns a stable ranked list derived from the query, no model involved."""

    name = "fixed"

    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id

    def retrieve(self, query: str, k: int):
        seed = len(query)
        out = []
        for i in range(k):
            start = (seed * 37 + i * 1800) % 50_000
            out.append(
                ScoredChunk(
                    chunk=Chunk(
                        chunk_id=f"{self.doc_id}::{i:05d}",
                        doc_id=self.doc_id,
                        start=start,
                        end=start + 1700,
                        text="x" * 1700,
                    ),
                    score=1.0 - i * 0.01,
                )
            )
        return out


class FakeStore:
    def count(self) -> int:
        return 3867


@pytest.fixture
def wired(monkeypatch):
    import src.eval.runner as runner

    monkeypatch.setattr(runner, "build_store", lambda cfg, root: FakeStore())
    monkeypatch.setattr(
        runner,
        "build_retriever",
        lambda cfg, emb, store, chunks=None: FixedRetriever("alk-10k-fy2023"),
    )
    monkeypatch.setattr(runner, "DenseEmbedder", lambda cfg: object())
    return runner


def _run(runner, tmp_path, items, eval_path):
    cfg = load_resolved("configs/arms/a_dense.yaml")
    run_dir = runner.run_arm(cfg, items, eval_path, None, tmp_path, REPO_ROOT)
    return json.loads((run_dir / "metrics.json").read_text())


def _retrieval_columns(run_dir: Path) -> list[dict]:
    return [
        {k: json.loads(line)[k] for k in ("item_id", "retrieved", "metrics")}
        for line in (run_dir / "per_item.jsonl").read_text().splitlines()
    ]


def test_same_arm_twice_produces_identical_metrics(wired, tmp_path):
    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)

    first = _run(wired, tmp_path / "a", items, eval_path)
    second = _run(wired, tmp_path / "b", items, eval_path)

    assert first == second, "identical arms produced different metrics"


def test_same_arm_twice_produces_identical_retrieval_records(wired, tmp_path):
    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)
    cfg = load_resolved("configs/arms/a_dense.yaml")

    a = wired.run_arm(cfg, items, eval_path, None, tmp_path / "a", REPO_ROOT)
    b = wired.run_arm(cfg, items, eval_path, None, tmp_path / "b", REPO_ROOT)

    assert _retrieval_columns(a) == _retrieval_columns(b)


def test_run_directory_carries_the_config_hash(wired, tmp_path):
    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)
    cfg = load_resolved("configs/arms/a_dense.yaml")

    run_dir = wired.run_arm(cfg, items, eval_path, None, tmp_path, REPO_ROOT)
    assert cfg.config_hash() in run_dir.name


def test_unanswerable_items_are_excluded_from_retrieval_metrics(wired, tmp_path):
    """Spec Section 6. An arm that retrieves nothing would otherwise score
    perfectly on every unanswerable item."""
    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)

    metrics = _run(wired, tmp_path, items, eval_path)
    assert metrics["items_evaluated"] == 5
    assert metrics["items_scored_for_retrieval"] == 4


# ------------------------------------------------- generation path (M8/S7)


class FakeGemini:
    """Stands in for both the generator and the judge."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.usage = type("U", (), {"as_dict": lambda self: {"calls": 1}})()
        self.prompts: list[str] = []

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.prompts.append(prompt)
        if "Grade the ANSWER" in prompt:
            return '{"faithful": true, "correct": true, "reason": "ok"}'
        return "The answer is 8,000 [1]."


def test_generation_path_runs_end_to_end(wired, tmp_path, monkeypatch):
    """Exercises the --generate branch with fakes.

    This exists because the generation wiring shipped with a type error that
    the rest of the suite could not see: the runner handed generate_answer a
    list of Chunk where it expected ScoredChunk, and nothing failed until a
    real run burned API quota to find out.
    """
    monkeypatch.setattr(wired, "GeminiClient", FakeGemini)

    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)
    cfg = load_resolved("configs/arms/a_dense.yaml")
    run_dir = wired.run_arm(cfg, items, eval_path, None, tmp_path, REPO_ROOT, generate=True)

    metrics = json.loads((run_dir / "metrics.json").read_text())
    answer = metrics["answer"]
    assert answer["status"] == "measured"
    assert answer["judged"] >= 1
    # Section 7: these may not be published until hand-graded.
    assert answer["verified"] is False
    assert answer["judge_agreement"] is None

    rows = [json.loads(line) for line in (run_dir / "per_item.jsonl").read_text().splitlines()]
    assert any(r["answer"] is not None for r in rows)
    assert any(r["judge"] is not None for r in rows)

    timing = json.loads((run_dir / "timing.json").read_text())
    assert timing["tokens"]["generator"] is not None


def test_generation_is_off_by_default(wired, tmp_path):
    """A run must never spend API quota unless asked."""
    eval_path = REPO_ROOT / "evalset" / "dummy_smoke_v0.jsonl"
    items = load_eval_set(eval_path)
    metrics = _run(wired, tmp_path / "nogen", items, eval_path)
    assert metrics["answer"]["status"] == "not_measured"
    assert json.loads((tmp_path / "nogen").glob("*/timing.json").__next__().read_text())[
        "tokens"
    ] is None
