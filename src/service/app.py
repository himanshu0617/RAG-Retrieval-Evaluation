"""FastAPI surface over the retrieval ladder (spec M8).

    uv run uvicorn src.service.app:app --reload

Which arm is served is a deployment choice, not a hardcoded one: set
``RAGVAL_ARM`` to any arm config. It defaults to the full treatment (D), but
that default is not a claim -- until the ladder has run on the test split,
nothing here knows which arm is best, and the README states which arm the
service runs and why.

Two properties this module is built around.

*Nothing is constructed in the request path.* Models, the vector store, the
BM25 index and the Gemini client are all built once during startup and warmed
before the app reports healthy. Spec Section 13 forbids index construction per
request, and beyond that a cold first request would report a latency no real
request ever experiences -- the same trap the eval runner sidesteps with its
warmup.

*Generation degrades, retrieval does not.* Without ``GEMINI_API_KEY`` the
service still retrieves and still cites; it simply returns a null answer and
says why. Retrieval is the thing under test and it runs fully offline, so an
absent API key must not take the service down with it.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import REPO_ROOT, ResolvedConfig, load_resolved
from src.env import load_dotenv
from src.eval.runner import build_retriever
from src.generate.answer import Answer, generate_answer
from src.generate.client import GeminiClient, GeminiUnavailableError
from src.index.dense import DenseEmbedder
from src.index.store import ScoredChunk, build_store
from src.ingest.pipeline import build_chunks
from src.logging_setup import configure_logging, get_logger
from src.retrieve.base import Retriever
from src.service.cache import SemanticCache, make_scope_key
from src.service.tracing import new_request_id, span

log = get_logger(__name__)

DEFAULT_ARM = "configs/arms/d_fusion_rerank.yaml"

# The entities that decide an answer on this corpus. The cache gates on these
# because measurement showed cosine similarity alone cannot: a year-swapped
# question scores HIGHER against the original than a genuine paraphrase does.
# See tuning/cache_probe_report.json.
CARRIERS = {
    "alk": ["Alaska Air Group", "Alaska"],
    "jblu": ["JetBlue Airways", "JetBlue"],
    "algt": ["Allegiant Travel", "Allegiant"],
}
# Midpoint of the band that scored 100% hit rate at 0% false hits on the probe set.
CACHE_THRESHOLD = 0.80


# --------------------------------------------------------------- app state


@dataclass
class Service:
    """Everything built once at startup and shared across requests."""

    cfg: ResolvedConfig
    retriever: Retriever
    chunks_indexed: int
    client: GeminiClient | None = None
    embedder: DenseEmbedder | None = None
    cache: SemanticCache | None = None
    generation_disabled_reason: str | None = None
    warmup_ms: float = 0.0
    ready: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


STATE: dict[str, Service] = {}


def build_service(arm_path: str | None = None) -> Service:
    cfg = load_resolved(arm_path or os.environ.get("RAGVAL_ARM") or DEFAULT_ARM)
    store = build_store(cfg.base.store, REPO_ROOT)

    if cfg.arm.use_dense and store.count() == 0:
        raise RuntimeError(
            "the vector store is empty. Build the index before serving:\n"
            "    uv run python scripts/build_index.py"
        )

    chunks = build_chunks(cfg.base) if cfg.arm.use_sparse else None
    if chunks is not None and cfg.arm.use_dense and len(chunks) != store.count():
        raise RuntimeError(
            f"chunk/index mismatch: {len(chunks):,} chunks vs {store.count():,} indexed. "
            "Rebuild: uv run python scripts/build_index.py --rebuild"
        )

    embedder = DenseEmbedder(cfg.base.embedding)
    retriever = build_retriever(cfg, embedder, store, chunks)

    client: GeminiClient | None = None
    reason: str | None = None
    try:
        client = GeminiClient(cfg.base.generator)
    except GeminiUnavailableError as exc:
        # Not fatal. Retrieval is the thing under test and runs offline.
        reason = str(exc).splitlines()[0]
        log.warning("generation_unavailable", reason=reason)

    started = time.perf_counter()
    retriever.retrieve("warmup", cfg.arm.candidate_depth)
    warmup_ms = (time.perf_counter() - started) * 1000.0
    log.info("service_warm", arm=cfg.arm.name, warmup_ms=round(warmup_ms, 1))

    return Service(
        cfg=cfg,
        retriever=retriever,
        chunks_indexed=store.count() or (len(chunks) if chunks else 0),
        client=client,
        embedder=embedder,
        cache=SemanticCache(threshold=CACHE_THRESHOLD, key_fn=make_scope_key(CARRIERS)),
        generation_disabled_reason=reason,
        warmup_ms=warmup_ms,
        ready=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(fmt=os.environ.get("RAGVAL_LOG_FORMAT", "json"))
    load_dotenv()
    STATE["service"] = build_service()
    yield
    STATE.clear()


app = FastAPI(
    title="RAG Retrieval Evaluation",
    description="Hybrid retrieval with cross-encoder reranking, measured against a dense baseline.",
    version="0.1.0",
    lifespan=lifespan,
)


# ----------------------------------------------------------------- schemas


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int | None = Field(
        default=None, ge=1, le=50, description="Passages to cite; defaults to the configured k."
    )


class Citation(BaseModel):
    """A retrieved passage, with the offsets needed to verify it.

    ``doc_id`` plus ``start``/``end`` index into the rendered document text,
    so a caller can slice the source and confirm the quote independently.
    That verifiability is the reason character spans are carried all the way
    through the pipeline.
    """

    rank: int
    chunk_id: str
    doc_id: str
    start: int
    end: int
    score: float
    cited_by_model: bool
    text: str


class QueryResponse(BaseModel):
    question: str
    arm: str
    config_hash: str
    answer: str | None
    abstained: bool
    generation_available: bool
    generation_note: str | None = None
    invalid_citations: list[int] = []
    citations: list[Citation]
    timings_ms: dict[str, float]
    cache_hit: bool = False


class HealthResponse(BaseModel):
    status: str
    arm: str
    config_hash: str
    store: str
    chunks_indexed: int
    generation_available: bool
    generation_note: str | None = None
    warmup_ms: float


# ------------------------------------------------------------------ routes


def _service() -> Service:
    svc = STATE.get("service")
    if svc is None or not svc.ready:
        raise HTTPException(status_code=503, detail="service is still starting")
    return svc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = _service()
    return HealthResponse(
        status="ok",
        arm=svc.cfg.arm.name,
        config_hash=svc.cfg.config_hash(),
        store=str(svc.cfg.base.store.kind),
        chunks_indexed=svc.chunks_indexed,
        generation_available=svc.client is not None,
        generation_note=svc.generation_disabled_reason,
        warmup_ms=round(svc.warmup_ms, 2),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    svc = _service()
    rid = new_request_id()
    k = req.k or svc.cfg.base.eval.k_primary
    timings: dict[str, float] = {}

    # Cache lookup first. A hit returns the stored response verbatim, so the
    # cached answer's citations still point at the passages that produced it.
    cached = None
    if svc.cache is not None and svc.embedder is not None:
        started = time.perf_counter()
        with span("cache_lookup"):
            vector = svc.embedder.encode_query(req.question)
            outcome = svc.cache.lookup(vector, question=req.question)
        timings["cache_lookup"] = round((time.perf_counter() - started) * 1000.0, 2)
        if outcome.hit:
            cached = outcome.value
    if cached is not None:
        response = cached.model_copy(
            update={"question": req.question, "cache_hit": True, "timings_ms": timings}
        )
        log.info("cache_hit", request_id=rid, matched=outcome.best_question)
        return response

    started = time.perf_counter()
    depth = max(k, svc.cfg.arm.candidate_depth)
    with span("retrieval", depth=depth):
        scored: list[ScoredChunk] = svc.retriever.retrieve(req.question, depth)
    retrieval_ms = (time.perf_counter() - started) * 1000.0

    pop = getattr(svc.retriever, "pop_stage_timings", None)
    stages = pop() if pop is not None else {}
    timings.update(
        {s: round(v, 2) for s, v in stages.items()} or {"retrieval": round(retrieval_ms, 2)}
    )
    timings["retrieval_total"] = round(retrieval_ms, 2)

    top = scored[:k]

    answer: Answer | None = None
    if svc.client is not None:
        started = time.perf_counter()
        with span("generation", passages=len(top)):
            answer = generate_answer(svc.client, req.question, top)
        timings["generation"] = round((time.perf_counter() - started) * 1000.0, 2)

    timings["total"] = round(
        sum(timings[s] for s in ("retrieval_total", "generation") if s in timings), 2
    )

    cited = set(answer.cited_chunk_ids) if answer else set()
    response = QueryResponse(
        question=req.question,
        arm=svc.cfg.arm.name,
        config_hash=svc.cfg.config_hash(),
        answer=(answer.text if answer else None),
        abstained=bool(answer and answer.abstained),
        generation_available=svc.client is not None,
        generation_note=svc.generation_disabled_reason,
        invalid_citations=(answer.invalid_citations if answer else []),
        citations=[
            Citation(
                rank=rank,
                chunk_id=s.chunk.chunk_id,
                doc_id=s.chunk.doc_id,
                start=s.chunk.start,
                end=s.chunk.end,
                score=round(float(s.score), 6),
                cited_by_model=s.chunk.chunk_id in cited,
                text=s.chunk.text,
            )
            for rank, s in enumerate(top, start=1)
        ],
        timings_ms=timings,
    )

    # Only successful, grounded answers are cached. Caching an abstention or an
    # answer with an invalid citation would serve that fault to every later
    # paraphrase of the question instead of just the one that produced it.
    if svc.cache is not None and svc.embedder is not None and answer and answer.is_grounded:
        if not answer.abstained:
            svc.cache.put(req.question, vector, response)
    return response
