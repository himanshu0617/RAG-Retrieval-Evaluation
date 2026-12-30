"""Pydantic config models.

Two layers, deliberately separated:

* ``BaseConfig`` is everything the spec requires to be IDENTICAL across arms --
  corpus snapshot, chunker, embedding model, generator, prompt template, k, and
  eval set version. Section 2.3: "Only the retrieval path varies between arms."
* ``ArmConfig`` is the retrieval path, and nothing else.

``ResolvedConfig`` fuses the two and is what gets hashed into the run directory
name and written to ``config.resolved.yaml`` in every run artifact.

Several spec rules are enforced here as validators rather than left to
discipline, because they are the rules most easily broken by accident:

* Gemini model ids may not be ``-latest`` aliases (Section 3).
* Generator and judge temperature must be 0 (Section 3).
* Embedding and reranker models must be pinned by revision hash (Section 3).
"""

from __future__ import annotations

import hashlib
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parent.parent


class Frozen(BaseModel):
    """Base for every config model: immutable, and typos are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------
# Base config -- held fixed across every arm
# --------------------------------------------------------------------------


class CorpusConfig(Frozen):
    manifest_path: Path = Path("corpus/manifest.json")
    raw_dir: Path = Path("corpus/raw")
    text_dir: Path = Path("corpus/text")


class ChunkerConfig(Frozen):
    """Chunking must retain source character spans -- see M2.

    ``max_chars``/``overlap_chars`` are in characters, not tokens, because gold
    labels are character spans into the source document and the resolver works
    in character space. Converting through a tokenizer would add a lossy step
    between the label and the thing it labels.
    """

    strategy: Literal["recursive_char"] = "recursive_char"
    max_chars: int = Field(default=1800, gt=0)
    overlap_chars: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def _overlap_fits(self) -> ChunkerConfig:
        if self.overlap_chars >= self.max_chars:
            raise ValueError(
                f"overlap_chars ({self.overlap_chars}) must be < max_chars ({self.max_chars})"
            )
        return self


class EmbeddingConfig(Frozen):
    model_id: str = "BAAI/bge-small-en-v1.5"
    revision: str = Field(
        ...,
        description="Exact HF revision hash. Pinning by tag or branch is not reproducible.",
    )
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = Field(default=32, gt=0)
    normalize: bool = True
    device: str = Field(
        default="cpu",
        description=(
            "Pinned, and part of the config hash, because float arithmetic "
            "differs between CPU and MPS/CUDA. Two arms embedded on different "
            "devices are not comparable, so the device must travel with the "
            "run artifact rather than being an invisible property of whoever "
            "ran it. CPU is the default because it reproduces anywhere."
        ),
    )

    @field_validator("revision")
    @classmethod
    def _looks_like_a_commit(cls, v: str) -> str:
        if v in {"main", "master", "latest"} or len(v) < 7:
            raise ValueError(
                f"embedding revision {v!r} is not a pinned commit hash; "
                "reproducibility requires an exact revision"
            )
        return v


class RerankerConfig(Frozen):
    # The spec names ms-marco-MiniLM-L-6-v2; that repo was renamed upstream and
    # the old path now redirects here. Same model, current canonical id.
    model_id: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    revision: str = Field(..., description="Exact HF revision hash.")
    batch_size: int = Field(default=32, gt=0)
    device: str = "cpu"
    # The model's input window. Chunks here run to ~450 tokens against a model
    # trained on ~100-token passages, so where the truncation falls is a real
    # experimental variable rather than a library default. Pinned and hashed.
    max_length: int = Field(default=512, gt=0, le=512)

    @field_validator("revision")
    @classmethod
    def _looks_like_a_commit(cls, v: str) -> str:
        if v in {"main", "master", "latest"} or len(v) < 7:
            raise ValueError(f"reranker revision {v!r} is not a pinned commit hash")
        return v


class StoreKind(StrEnum):
    chroma = "chroma"
    qdrant = "qdrant"


class StoreConfig(Frozen):
    """Chroma for dev, Qdrant for production, behind one interface (M9 parity)."""

    kind: StoreKind = StoreKind.chroma
    path: Path = Path("indexes")
    collection: str = "corpus_v1"
    qdrant_url: str = "http://localhost:6333"
    hnsw_ef_search: int = Field(
        default=128,
        gt=0,
        description="Recorded in config and reported for its recall cost (Section 10).",
    )


class GeminiConfig(Frozen):
    """Generation and judging. Temperature 0 and no -latest aliases, per Section 3."""

    model_id: str
    temperature: float = 0.0
    max_output_tokens: int = Field(default=1024, gt=0)
    max_concurrency: int = Field(
        default=2,
        gt=0,
        description="Free-tier per-minute limits are low; a rate-limited run "
        "produces a partial result set that looks real.",
    )
    max_retries: int = Field(default=5, ge=0)
    timeout_s: float = Field(
        default=90.0,
        gt=0,
        description=(
            "Per-request timeout. Without one the SDK waits forever: a single "
            "hung request stalled a 110-item drafting run indefinitely, with no "
            "error and no progress."
        ),
    )
    requests_per_minute: int = Field(
        default=12,
        gt=0,
        description=(
            "Proactive client-side rate limit. Free-tier limits are per-minute "
            "and low; discovering them by failing wastes quota, because a "
            "rejected request still counts against it."
        ),
    )

    @field_validator("model_id")
    @classmethod
    def _no_floating_alias(cls, v: str) -> str:
        if "latest" in v:
            raise ValueError(
                f"model_id {v!r} is a floating alias; Section 3 requires an "
                "explicit versioned model id so runs stay reproducible"
            )
        return v

    @field_validator("temperature")
    @classmethod
    def _must_be_zero(cls, v: float) -> float:
        if v != 0.0:
            raise ValueError(f"temperature must be 0 (Section 3), got {v}")
        return v


class PromptsConfig(Frozen):
    """Prompt templates are pinned by path + hash so a silent edit can't drift
    between arms. The hash is recorded into every run artifact."""

    answer_template: Path = Path("src/generate/prompts/answer_v1.txt")
    judge_template: Path = Path("src/generate/prompts/judge_v1.txt")


class EvalConfig(Frozen):
    eval_set_path: Path = Path("evalset/eval_set_v1.jsonl")
    split_path: Path = Path("evalset/split.json")
    eval_set_version: str = "1.0"
    k_primary: int = Field(default=5, gt=0)
    k_secondary: int = Field(default=10, gt=0)
    bootstrap_iterations: int = Field(default=10_000, gt=0)
    bootstrap_seed: int = 20240921
    overlap_threshold: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Gold span counts as hit at >=50% overlap, or full containment.",
    )

    @model_validator(mode="after")
    def _k_ordering(self) -> EvalConfig:
        if self.k_secondary < self.k_primary:
            raise ValueError("k_secondary must be >= k_primary")
        return self


class LatencyBudget(Frozen):
    """Decided BEFORE measuring, per Section 10. Total 5s p95."""

    p95_total_ms: int = Field(default=5000, gt=0)
    p95_retrieval_ms: int = Field(default=300, gt=0)
    p95_rerank_ms: int = Field(default=700, gt=0)
    p95_generation_ms: int = Field(default=4000, gt=0)

    @model_validator(mode="after")
    def _components_fit_total(self) -> LatencyBudget:
        parts = self.p95_retrieval_ms + self.p95_rerank_ms + self.p95_generation_ms
        if parts > self.p95_total_ms:
            raise ValueError(
                f"stage budgets sum to {parts}ms, over the {self.p95_total_ms}ms total"
            )
        return self


class BaseConfig(Frozen):
    """Everything held fixed across arms."""

    dataset_version: str = "original-manifest-v1"
    corpus: CorpusConfig = CorpusConfig()
    chunker: ChunkerConfig
    embedding: EmbeddingConfig
    reranker: RerankerConfig
    store: StoreConfig = StoreConfig()
    generator: GeminiConfig
    judge: GeminiConfig
    prompts: PromptsConfig = PromptsConfig()
    eval: EvalConfig = EvalConfig()
    latency: LatencyBudget = LatencyBudget()


# --------------------------------------------------------------------------
# Arm config -- the retrieval path, and only the retrieval path
# --------------------------------------------------------------------------


class ArmConfig(Frozen):
    """One rung of the ablation ladder (Section 9).

    Note what is absent: no chunker, no embedding model, no generator, no k.
    Those live in BaseConfig precisely so an arm cannot accidentally vary them.
    """

    name: str
    description: str
    use_dense: bool = True
    use_sparse: bool = False
    fusion: Literal["none", "rrf"] = "none"
    rrf_k: int = Field(default=60, gt=0, description="RRF constant; tuned on dev only.")
    candidate_depth: int = Field(
        default=5,
        gt=0,
        description="Candidates retrieved before reranking. Tuned on dev only.",
    )
    fusion_pool_depth: int | None = Field(
        default=None,
        gt=0,
        description=(
            "How deep each component list runs before fusion. None means 'as deep as "
            "the requested result count'. Tuned on dev only."
        ),
    )
    rerank: bool = False

    @model_validator(mode="after")
    def _coherent(self) -> ArmConfig:
        if self.fusion_pool_depth is not None and self.fusion == "none":
            raise ValueError(
                f"arm {self.name!r} sets fusion_pool_depth but does no fusion; the knob "
                "would be silently ignored"
            )
        if not self.use_dense and not self.use_sparse:
            raise ValueError(f"arm {self.name!r} retrieves nothing")
        if self.fusion == "rrf" and not (self.use_dense and self.use_sparse):
            raise ValueError(f"arm {self.name!r} sets fusion=rrf but does not use both retrievers")
        if self.fusion == "none" and self.use_dense and self.use_sparse:
            raise ValueError(f"arm {self.name!r} uses both retrievers but no fusion strategy")
        return self


class ResolvedConfig(Frozen):
    """Base + arm, as actually executed. This is what gets hashed and written
    to ``config.resolved.yaml`` in the run artifact."""

    base: BaseConfig
    arm: ArmConfig

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.model_dump_json())

    def config_hash(self) -> str:
        """Stable 12-char hash over the fully resolved config.

        ``sort_keys`` matters: dict ordering must not change the hash, or the
        same config would land in two different run directories.
        """
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    full = path if path.is_absolute() else REPO_ROOT / path
    if not full.exists():
        raise FileNotFoundError(f"config file not found: {full}")
    with full.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"{full} did not parse to a mapping")
    return loaded


def load_base(path: Path | str = Path("configs/base.yaml")) -> BaseConfig:
    data = _read_yaml(Path(path))

    corpus = dict(data.get("corpus", {}))
    corpus_env = {
        "manifest_path": "RAGVAL_CORPUS_MANIFEST_PATH",
        "raw_dir": "RAGVAL_CORPUS_RAW_DIR",
        "text_dir": "RAGVAL_CORPUS_TEXT_DIR",
    }
    for field_name, env_name in corpus_env.items():
        value = os.environ.get(env_name)
        if value:
            corpus[field_name] = value
    if corpus:
        data["corpus"] = corpus

    store = dict(data.get("store", {}))
    collection = os.environ.get("RAGVAL_STORE_COLLECTION")
    if collection:
        store["collection"] = collection
    if store:
        data["store"] = store

    dataset_version = os.environ.get("RAGVAL_DATASET_VERSION")
    if dataset_version:
        data["dataset_version"] = dataset_version

    return BaseConfig.model_validate(data)


def load_arm(path: Path | str) -> ArmConfig:
    return ArmConfig.model_validate(_read_yaml(Path(path)))


def load_resolved(
    arm_path: Path | str,
    base_path: Path | str = Path("configs/base.yaml"),
) -> ResolvedConfig:
    """Load and fuse base + arm into the config that a run actually executes."""
    return ResolvedConfig(base=load_base(base_path), arm=load_arm(arm_path))


def dump_resolved(cfg: ResolvedConfig, dest: Path) -> None:
    """Write ``config.resolved.yaml`` into a run artifact directory."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=True, default_flow_style=False)
