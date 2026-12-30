"""Executes one arm end to end and writes a run artifact.

At M3 this is a skeleton: dense retrieval runs for real, generation and judging
are not wired up, and metrics are explicitly absent rather than stubbed with
plausible-looking zeros. metrics.json says ``"status": "not_implemented"`` and
carries no numbers at all -- a zero in that file would be a fabricated metric
the moment anyone glanced at it, which spec Section 2.1 forbids outright.

M5 fills in metrics, M6 the remaining retrieval arms, M8 generation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT, ResolvedConfig
from src.eval.artifact import RunArtifact, StageTimer
from src.eval.dataset import EvalItem, Split, load_eval_set, load_split, select
from src.eval.metrics import aggregate, score_item
from src.generate.answer import Answer, generate_answer
from src.generate.client import GeminiClient, GeminiQuotaExhaustedError, GeminiUnavailableError
from src.generate.judge import PROMPT_VERSION, abstention_metrics, aggregate_verdicts, judge_answer
from src.index.dense import DenseEmbedder
from src.index.sparse import BM25Index, SparseRetriever
from src.index.store import VectorStore, build_store
from src.ingest.chunker import Chunk
from src.ingest.pipeline import build_chunks
from src.logging_setup import get_logger
from src.retrieve.base import DenseRetriever, Retriever
from src.retrieve.fusion import FusionRetriever
from src.retrieve.rerank import CrossEncoderReranker, RerankingRetriever

log = get_logger(__name__)


def build_retriever(
    cfg: ResolvedConfig,
    embedder: DenseEmbedder,
    store: VectorStore,
    chunks: list[Chunk] | None = None,
) -> Retriever:
    """Assemble the retrieval path this arm describes.

    Every branch here is driven by the arm config and nothing else. That is the
    mechanism behind the spec's rule that only the retrieval path varies: the
    chunker, the embedding model, k and the generator are not reachable from
    this function, so no arm can quietly change them.
    """
    arm = cfg.arm

    dense = DenseRetriever(embedder, store) if arm.use_dense else None
    sparse = None
    if arm.use_sparse:
        if chunks is None:
            raise ValueError(
                f"arm {arm.name!r} uses BM25, which is built from chunks, but none were "
                "supplied. run_arm() builds them; a direct caller must too."
            )
        sparse = SparseRetriever(BM25Index(chunks))

    base: Retriever
    if arm.fusion == "rrf":
        assert dense is not None and sparse is not None  # guaranteed by ArmConfig
        base = FusionRetriever(
            dense=dense,
            sparse=sparse,
            rrf_k=arm.rrf_k,
            pool_depth=arm.fusion_pool_depth,
        )
    elif dense is not None:
        base = dense
    else:
        assert sparse is not None  # ArmConfig forbids retrieving nothing
        base = sparse

    if not arm.rerank:
        return base

    return RerankingRetriever(
        base=base,
        reranker=CrossEncoderReranker(cfg.base.reranker),
        candidate_depth=arm.candidate_depth,
    )


def _retrieval_record(scored, k: int) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": s.chunk.chunk_id,
            "doc_id": s.chunk.doc_id,
            "start": s.chunk.start,
            "end": s.chunk.end,
            "score": round(float(s.score), 6),
        }
        for rank, s in enumerate(scored[:k], start=1)
    ]


def run_arm(
    cfg: ResolvedConfig,
    items: list[EvalItem],
    eval_path: Path,
    split_path: Path | None,
    runs_root: Path,
    repo_root: Path = REPO_ROOT,
    split: str = "unknown",
    generate: bool = False,
) -> Path:
    """Execute one arm over ``items`` and write its run artifact."""
    embedder = DenseEmbedder(cfg.base.embedding)
    store = build_store(cfg.base.store, repo_root)

    if cfg.arm.use_dense and store.count() == 0:
        raise RuntimeError(
            "the vector store is empty. Build the index first:\n"
            "    uv run python scripts/build_index.py"
        )

    # BM25 is rebuilt from chunks at run time while the dense index is
    # persisted, so the two can drift apart if the chunker config changed since
    # build_index.py last ran. That drift is invisible in the metrics -- both
    # arms would return plausible chunks, scored against offsets belonging to a
    # different chunking -- so it is checked rather than trusted.
    chunks: list[Chunk] | None = None
    if cfg.arm.use_sparse:
        chunks = build_chunks(cfg.base)
        if cfg.arm.use_dense and len(chunks) != store.count():
            raise RuntimeError(
                f"chunk count mismatch: chunking now yields {len(chunks):,} chunks but the "
                f"vector store holds {store.count():,}. The index was built from a different "
                "chunker config. Rebuild it:\n"
                "    uv run python scripts/build_index.py --rebuild"
            )

    retriever = build_retriever(cfg, embedder, store, chunks)

    # Warm the model before timing anything. sentence-transformers loads lazily,
    # so without this the first query absorbs several seconds of model
    # construction and the run reports a p95 that no served request would ever
    # experience. Latency is a first-class result here (spec Section 7), not a
    # footnote, so it gets measured on a warm path.
    warmup_started = time.perf_counter()
    # Warmed at the arm's real depth, not k=1: the reranker's batching path is
    # part of what is being timed, and a one-pair warmup would leave the first
    # real query paying for the first full batch.
    retriever.retrieve("warmup", cfg.arm.candidate_depth)
    warmup_ms = (time.perf_counter() - warmup_started) * 1000.0
    log.info("warmup_complete", ms=round(warmup_ms, 1))

    # Clients are built BEFORE the artifact directory exists. Failing the key
    # check afterwards would leave a half-written run on disk that looks like
    # a result until you open it.
    gen_client: GeminiClient | None = None
    judge_client: GeminiClient | None = None
    if generate:
        try:
            gen_client = GeminiClient(cfg.base.generator)
            judge_client = GeminiClient(cfg.base.judge)
        except GeminiUnavailableError as exc:
            raise RuntimeError(
                f"--generate needs a Gemini key: {str(exc).splitlines()[0]}"
            ) from exc

    timer = StageTimer()

    with RunArtifact(runs_root, cfg, repo_root, split) as artifact:
        artifact.write_config()
        artifact.write_versions(
            {"store": {"kind": str(cfg.base.store.kind), "chunks_indexed": store.count()}}
        )
        artifact.write_corpus_manifest_sha()
        artifact.write_evalset(eval_path, split_path, len(items), split)

        answers: dict[str, Answer] = {}
        verdicts = []
        quota_stopped_at: int | None = None

        k_primary = cfg.base.eval.k_primary
        k_secondary = cfg.base.eval.k_secondary
        threshold = cfg.base.eval.overlap_threshold
        primary_scores = []
        secondary_scores = []

        for item in items:
            started = time.perf_counter()
            scored = retriever.retrieve(item.question, cfg.arm.candidate_depth)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            # Arms that rerank report the split; arms that do not have only the
            # one stage. Either way the total is the measured wall time, so the
            # stages always reconcile against it.
            stages = {"retrieval": elapsed_ms}
            pop = getattr(retriever, "pop_stage_timings", None)
            if pop is not None:
                reported = pop()
                if reported:
                    stages = reported
            for stage, ms in stages.items():
                timer.record(stage, ms)
            timer.record("retrieval_total", elapsed_ms)

            # Named distinctly from the corpus-level `chunks` that feeds BM25.
            # Rebinding that name here shadowed it for the rest of the function,
            # which is harmless only for as long as nothing after this loop
            # needs the corpus.
            retrieved = [s.chunk for s in scored]
            item_metrics = None
            if item.scored_for_retrieval:
                at_k = score_item(retrieved, item, k_primary, threshold)
                at_k2 = score_item(retrieved, item, k_secondary, threshold)
                primary_scores.append(at_k)
                secondary_scores.append(at_k2)
                item_metrics = {
                    f"recall@{k_primary}": at_k.recall,
                    f"mrr@{k_primary}": round(at_k.mrr, 6),
                    f"precision@{k_primary}": round(at_k.precision, 6),
                    f"ndcg@{k_secondary}": round(at_k2.ndcg, 6),
                }

            answer_record = None
            judge_record = None
            gen_ms = None
            if gen_client is not None and quota_stopped_at is None:
                try:
                    gen_started = time.perf_counter()
                    answer = generate_answer(gen_client, item.question, scored[:k_primary])
                    gen_ms = (time.perf_counter() - gen_started) * 1000.0
                    timer.record("generation", gen_ms)
                    answers[item.id] = answer
                    answer_record = {
                        "text": answer.text,
                        "abstained": answer.abstained,
                        "cited_chunk_ids": answer.cited_chunk_ids,
                        "invalid_citations": answer.invalid_citations,
                        "grounded": answer.is_grounded,
                    }
                    # Judging an abstention against a reference answer asks the
                    # wrong question; abstention is scored arithmetically instead.
                    if not answer.abstained and judge_client is not None:
                        verdict = judge_answer(
                            judge_client,
                            item.question,
                            answer.text,
                            scored[:k_primary],
                            item.answer,
                        )
                        verdicts.append(verdict)
                        judge_record = verdict.as_dict()
                except GeminiQuotaExhaustedError as exc:
                    # Stop generating, keep every retrieval result already
                    # measured, and record where it stopped. A partial run that
                    # says so is worth more than a run that silently degrades.
                    quota_stopped_at = len(answers)
                    log.warning("quota_exhausted", after_items=quota_stopped_at, error=str(exc))
                except (ValueError, json.JSONDecodeError):
                    judge_record = {"error": "unparseable judge reply"}

            artifact.append_item(
                {
                    "item_id": item.id,
                    "question": item.question,
                    "type": item.type,
                    "scored_for_retrieval": item.scored_for_retrieval,
                    "metrics": item_metrics,
                    "retrieved": _retrieval_record(scored, cfg.arm.candidate_depth),
                    "answer": answer_record,
                    "judge": judge_record,
                    "latency_ms": {
                        **{k: round(v, 3) for k, v in stages.items()},
                        "retrieval_total": round(elapsed_ms, 3),
                        **({"generation": round(gen_ms, 3)} if gen_ms is not None else {}),
                    },
                }
            )

        primary = aggregate(primary_scores)
        secondary = aggregate(secondary_scores)
        artifact.write_metrics(
            {
                "arm": cfg.arm.name,
                "config_hash": cfg.config_hash(),
                "items_evaluated": len(items),
                "items_scored_for_retrieval": len(primary_scores),
                "retrieval": {
                    f"recall@{k_primary}": round(primary["recall"], 6),
                    f"mrr@{k_primary}": round(primary["mrr"], 6),
                    f"precision@{k_primary}": round(primary["precision"], 6),
                    f"recall@{k_secondary}": round(secondary["recall"], 6),
                    f"ndcg@{k_secondary}": round(secondary["ndcg"], 6),
                },
                # Confidence intervals are arm-vs-arm and therefore live in the
                # comparison step, not in a single arm's artifact.
                "answer": (
                    {
                        "status": "measured",
                        **aggregate_verdicts(verdicts),
                        **abstention_metrics(items, answers),
                        "grounded_rate": round(
                            sum(a.is_grounded for a in answers.values()) / len(answers), 4
                        )
                        if answers
                        else 0.0,
                        "judge_model": cfg.base.judge.model_id,
                        "judge_prompt_version": PROMPT_VERSION,
                        # Section 7 requires hand-grading 20 items per arm and
                        # reporting agreement; below 85% these numbers must not
                        # be published. Null until that grading exists.
                        "judge_agreement": None,
                        "verified": False,
                        "note": (
                            "UNVERIFIED: judge agreement has not been hand-graded. "
                            "Section 7 withholds publication below 85% agreement."
                        ),
                        **(
                            {"quota_exhausted_after_items": quota_stopped_at}
                            if quota_stopped_at is not None
                            else {}
                        ),
                    }
                    if generate
                    else {
                        "status": "not_measured",
                        "note": "Run with --generate to measure answer quality.",
                    }
                ),
            }
        )
        artifact.write_timing(
            timer,
            {
                "note": (
                    "Retrieval only; generation is not wired up until M8. "
                    "Measured on a warm model -- see warmup_ms for the one-time "
                    "load cost, which is excluded from the percentiles."
                ),
                "warmup_ms": round(warmup_ms, 3),
                "tokens": (
                    {
                        "generator": gen_client.usage.as_dict() if gen_client else None,
                        "judge": judge_client.usage.as_dict() if judge_client else None,
                    }
                    if generate
                    else None
                ),
                # Left null deliberately rather than filled with a guess: the
                # free tier bills nothing, and inventing a paid-tier figure
                # would put an unmeasured number in a run artifact.
                "priced_cost_usd": None,
                "budget_ms": cfg.base.latency.model_dump(),
            },
        )

        log.info("arm_complete", arm=cfg.arm.name, items=len(items), path=str(artifact.dir))
        return artifact.dir


def load_items(
    cfg: ResolvedConfig,
    which: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[EvalItem], Path, Path | None, Split | None]:
    """Load the eval set and restrict it to one split."""
    eval_path = repo_root / cfg.base.eval.eval_set_path
    split_path = repo_root / cfg.base.eval.split_path

    items = load_eval_set(eval_path)
    split = load_split(split_path) if split_path.exists() else None
    if split is None and which != "all":
        raise FileNotFoundError(
            f"split file {split_path} not found, so --split {which} cannot be honoured. "
            "The split is a committed file, not something regenerated per run."
        )
    return select(items, split, which), eval_path, (split_path if split else None), split
