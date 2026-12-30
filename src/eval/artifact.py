"""Run artifacts.

Spec Section 6: a reader must be able to reconstruct exactly what produced any
number in the README. That is the whole purpose of this module -- every run
writes the seven files below, and every figure that ever appears in prose must
be traceable back to one of them.

    config.resolved.yaml   fully resolved config, including model ids
    versions.json          library versions, model revision hashes
    corpus.manifest.sha    checksum of the corpus manifest
    evalset.json           eval set version + split file hash
    per_item.jsonl         per question: retrieved chunks, answer, verdict, latency
    metrics.json           aggregates + bootstrap CIs
    timing.json            p50/p95 per stage, token counts, priced cost

Determinism note: the run *directory* carries a timestamp and the timing file
carries wall-clock measurements, so those differ between runs by design. Nothing
that feeds a reported metric may depend on them -- the determinism test compares
metrics.json and the retrieval columns of per_item.jsonl, which must be
byte-identical across two runs of the same arm.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from src.config import ResolvedConfig, dump_resolved
from src.eval.dataset import file_sha256
from src.logging_setup import get_logger

log = get_logger(__name__)

TRACKED_PACKAGES = (
    "sentence-transformers",
    "torch",
    "transformers",
    "chromadb",
    "qdrant-client",
    "rank-bm25",
    "google-genai",
    "numpy",
    "langchain-core",
    "pydantic",
)


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile.

    Deliberately not numpy's linear interpolation: an interpolated p95 over ~70
    questions reports a latency no request actually experienced.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    # Nearest-rank: rank = ceil(P/100 * N). Not round(x + 0.5), which lands on
    # banker's rounding and returns the 96th of 100 values for p95.
    rank = max(1, min(len(ordered), math.ceil(pct / 100.0 * len(ordered))))
    return float(ordered[rank - 1])


@dataclass
class StageTimer:
    """Accumulates per-stage latencies across items."""

    stages: dict[str, list[float]] = field(default_factory=dict)

    def record(self, stage: str, ms: float) -> None:
        self.stages.setdefault(stage, []).append(ms)

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            stage: {
                "count": len(vals),
                "p50_ms": round(percentile(vals, 50), 3),
                "p95_ms": round(percentile(vals, 95), 3),
                "mean_ms": round(sum(vals) / len(vals), 3) if vals else 0.0,
                "max_ms": round(max(vals), 3) if vals else 0.0,
            }
            for stage, vals in sorted(self.stages.items())
        }


class RunArtifact:
    """Creates and populates one run directory."""

    def __init__(
        self, root: Path, cfg: ResolvedConfig, repo_root: Path, split: str = "unknown"
    ) -> None:
        self.cfg = cfg
        self.repo_root = repo_root
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        # The split is in the directory name because the config hash cannot
        # distinguish dev from test -- the config is identical for both.
        self.dir = root / f"{stamp}_{cfg.arm.name}_{split}_{cfg.config_hash()}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._per_item = (self.dir / "per_item.jsonl").open("w", encoding="utf-8")
        log.info("run_artifact_created", path=str(self.dir), arm=cfg.arm.name)

    # -- the seven files ------------------------------------------------

    def write_config(self) -> None:
        dump_resolved(self.cfg, self.dir / "config.resolved.yaml")

    def write_versions(self, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {name: _package_version(name) for name in TRACKED_PACKAGES},
            "models": {
                "embedding": {
                    "model_id": self.cfg.base.embedding.model_id,
                    "revision": self.cfg.base.embedding.revision,
                    "device": self.cfg.base.embedding.device,
                },
                "reranker": {
                    "model_id": self.cfg.base.reranker.model_id,
                    "revision": self.cfg.base.reranker.revision,
                    "device": self.cfg.base.reranker.device,
                },
                "generator": {"model_id": self.cfg.base.generator.model_id},
                "judge": {"model_id": self.cfg.base.judge.model_id},
            },
        }
        if extra:
            payload.update(extra)
        self._dump("versions.json", payload)

    def write_corpus_manifest_sha(self) -> None:
        manifest = self.repo_root / self.cfg.base.corpus.manifest_path
        digest = file_sha256(manifest) if manifest.exists() else "MISSING"
        (self.dir / "corpus.manifest.sha").write_text(
            f"{digest}  {self.cfg.base.corpus.manifest_path}\n", encoding="utf-8"
        )

    def write_evalset(
        self,
        eval_path: Path,
        split_path: Path | None,
        n_items: int,
        split: str = "unknown",
    ) -> None:
        self._dump(
            "evalset.json",
            {
                # WHICH split, not just which file. Both splits live in the same
                # split.json with the same checksum, so without this a dev run and
                # a test run are indistinguishable from their artifacts -- and the
                # README may only quote test numbers.
                "split": split,
                "eval_set_version": self.cfg.base.eval.eval_set_version,
                "eval_set_path": str(eval_path.relative_to(self.repo_root))
                if eval_path.is_relative_to(self.repo_root)
                else str(eval_path),
                "eval_set_sha256": file_sha256(eval_path) if eval_path.exists() else "MISSING",
                "split_path": str(split_path) if split_path else None,
                "split_sha256": (
                    file_sha256(split_path) if split_path and split_path.exists() else None
                ),
                "items_evaluated": n_items,
            },
        )

    def append_item(self, record: dict[str, Any]) -> None:
        self._per_item.write(json.dumps(record, sort_keys=True) + "\n")

    def write_metrics(self, metrics: dict[str, Any]) -> None:
        self._dump("metrics.json", metrics)

    def write_timing(self, timer: StageTimer, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"stages": timer.summary()}
        payload.update(extra or {})
        self._dump("timing.json", payload)

    # -- plumbing -------------------------------------------------------

    def _dump(self, name: str, payload: Any) -> None:
        with (self.dir / name).open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")

    def close(self) -> None:
        if not self._per_item.closed:
            self._per_item.close()

    def __enter__(self) -> RunArtifact:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


REQUIRED_FILES = (
    "config.resolved.yaml",
    "versions.json",
    "corpus.manifest.sha",
    "evalset.json",
    "per_item.jsonl",
    "metrics.json",
    "timing.json",
)


def validate_artifact(run_dir: Path) -> list[str]:
    """Return the names of any required files that are missing or empty."""
    problems = []
    for name in REQUIRED_FILES:
        p = run_dir / name
        if not p.exists():
            problems.append(f"{name}: missing")
        elif p.stat().st_size == 0:
            problems.append(f"{name}: empty")
    return problems
