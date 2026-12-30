#!/usr/bin/env python
"""Dev-split sweep over the retrieval knobs M6 is allowed to tune.

    uv run python scripts/tune.py --stage fusion
    uv run python scripts/tune.py --stage rerank --rrf-k 60 --pool-depth 50

Spec Section 9 names exactly three tunable knobs -- candidate depth, the RRF
constant, and reranker choice -- and Section 2.2 says they are tuned on dev and
nowhere else. This script therefore refuses the test split outright rather than
offering it behind a flag: a knob chosen against test contaminates every number
downstream of it, and the failure is silent.

What this writes is NOT a result. Sweep output lands in ``tuning/`` and is
explicitly not a run artifact: no config hash, no per-item records, no
confidence intervals. Results come from ``scripts/run_arm.py`` on the test
split, once per arm, after the knobs are frozen.

The sweep is structured so the expensive work happens once. Dense and BM25
pools are retrieved a single time at the deepest depth in the grid, and every
fusion setting is then a pure reordering of lists already in memory. Likewise
each (question, chunk) pair is scored by the cross-encoder once and cached, so
sweeping candidate depth costs nothing extra.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.eval.dataset import EvalItem, load_eval_set, load_split, select  # noqa: E402
from src.eval.metrics import aggregate, score_item  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.sparse import BM25Index  # noqa: E402
from src.index.store import ScoredChunk, build_store  # noqa: E402
from src.ingest.pipeline import build_chunks  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402
from src.retrieve.base import DenseRetriever  # noqa: E402
from src.retrieve.fusion import rrf_fuse  # noqa: E402
from src.retrieve.rerank import CrossEncoderReranker  # noqa: E402

# The grids. Deliberately coarse: a fine grid over a dev split of this size
# fits noise, and every extra cell is another chance to pick a winner that is
# really a sampling artefact.
RRF_KS = [10, 20, 60, 120]
POOL_DEPTHS = [10, 25, 50, 100]
RERANK_DEPTHS = [10, 25, 50, 100]
MAX_POOL = max(POOL_DEPTHS + RERANK_DEPTHS)

# Reranker choice is the third knob Section 9 permits, and both candidates are
# named in the spec's own model table. Both are 512-token models, so neither is
# a "longer window" fix -- measurement showed 0 of 137 gold spans fall beyond
# the truncation point, so window length is not the constraint here. What
# differs is training data: MiniLM-L6 is MS MARCO only, with passages averaging
# roughly 60 tokens, against chunks whose median is 314. bge-reranker-base is
# trained on more diverse data with mined hard negatives, which is the axis
# that plausibly matters.
#
# Both are local and revision-pinned. A hosted reranker is excluded by the
# spec's own reasoning (line 62: reproducible with no API key) and could not be
# pinned anyway, which would break the determinism precondition.
RERANKER_CANDIDATES = {
    "minilm_l6": {
        "model_id": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    },
    "bge_base": {
        "model_id": "BAAI/bge-reranker-base",
        "revision": "2cfc18c9415c912f9d8155881c133215df768a70",
    },
}


class TestSplitRefused(RuntimeError):
    """Raised when a sweep is pointed at the test split."""


def load_dev_items(base, split_name: str) -> list[EvalItem]:
    if split_name != "dev":
        raise TestSplitRefused(
            f"refusing to sweep on the {split_name!r} split. Section 2.2: knobs are tuned "
            "on dev only. The test split is run once per arm, after tuning is frozen, via "
            "scripts/run_arm.py."
        )
    eval_path = REPO_ROOT / base.eval.eval_set_path
    split_path = REPO_ROOT / base.eval.split_path
    if not eval_path.exists():
        raise FileNotFoundError(
            f"eval set {eval_path} not found. Freeze it first:\n"
            "    uv run python scripts/buildset.py freeze"
        )
    if not split_path.exists():
        raise FileNotFoundError(f"split file {split_path} not found; freeze writes it too.")
    items = select(load_eval_set(eval_path), load_split(split_path), "dev")
    return [i for i in items if i.scored_for_retrieval]


def _score(pools: list[list[ScoredChunk]], items: list[EvalItem], k: int, threshold: float):
    scored = [
        score_item([s.chunk for s in pool], item, k, threshold)
        for pool, item in zip(pools, items, strict=True)
    ]
    return aggregate(scored)


def sweep_fusion(dense_pools, sparse_pools, items, base) -> list[dict]:
    """Grid over (rrf_k, pool_depth). Pure reordering -- no model calls."""
    k1, k2 = base.eval.k_primary, base.eval.k_secondary
    thr = base.eval.overlap_threshold
    rows = []

    for label, pools in (("dense_only", dense_pools), ("bm25_only", sparse_pools)):
        at1, at2 = _score(pools, items, k1, thr), _score(pools, items, k2, thr)
        rows.append(
            {
                "strategy": label,
                "rrf_k": None,
                "pool_depth": None,
                f"recall@{k1}": round(at1["recall"], 6),
                f"recall@{k2}": round(at2["recall"], 6),
                f"mrr@{k1}": round(at1["mrr"], 6),
            }
        )

    for rrf_k in RRF_KS:
        for depth in POOL_DEPTHS:
            fused = [
                rrf_fuse([d[:depth], s[:depth]], rrf_k)
                for d, s in zip(dense_pools, sparse_pools, strict=True)
            ]
            at1, at2 = _score(fused, items, k1, thr), _score(fused, items, k2, thr)
            rows.append(
                {
                    "strategy": "rrf",
                    "rrf_k": rrf_k,
                    "pool_depth": depth,
                    f"recall@{k1}": round(at1["recall"], 6),
                    f"recall@{k2}": round(at2["recall"], 6),
                    f"mrr@{k1}": round(at1["mrr"], 6),
                }
            )
    return rows


def sweep_rerank(
    dense_pools, sparse_pools, items, base, rrf_k: int, pool_depth: int, which: list[str]
) -> list[dict]:
    """Grid over (reranker, base pool, candidate depth).

    Also reports the pool ceiling at each depth: the recall the pool itself
    achieves before reranking. Reranking only reorders, so it can never exceed
    that ceiling. The gap between the two is the part of the problem reranking
    is failing to solve, and it is the number worth watching -- a reranked
    score sitting far below its own pool ceiling says the stage is the
    bottleneck, not the pool.
    """
    k1, k2 = base.eval.k_primary, base.eval.k_secondary
    thr = base.eval.overlap_threshold
    rows = []

    fused_pools = [
        rrf_fuse([d[:pool_depth], s[:pool_depth]], rrf_k)
        for d, s in zip(dense_pools, sparse_pools, strict=True)
    ]

    for nickname in which:
        spec = RERANKER_CANDIDATES[nickname]
        cfg = base.reranker.model_copy(update=spec)
        reranker = CrossEncoderReranker(cfg)
        # Scores are only comparable within one model, so the cache is per
        # reranker. Sharing it across models would silently mix two scales.
        cache: dict[tuple[int, str], float] = {}

        for label, pools in (("fusion", fused_pools), ("dense", dense_pools)):
            for depth in RERANK_DEPTHS:
                started = time.perf_counter()
                reranked = []
                for idx, (item, pool) in enumerate(zip(items, pools, strict=True)):
                    candidates = pool[:depth]
                    missing = [s for s in candidates if (idx, s.chunk.chunk_id) not in cache]
                    if missing:
                        scores = reranker.score(item.question, [s.chunk.text for s in missing])
                        for s, sc in zip(missing, scores, strict=True):
                            cache[(idx, s.chunk.chunk_id)] = sc
                    rescored = [
                        ScoredChunk(chunk=s.chunk, score=cache[(idx, s.chunk.chunk_id)])
                        for s in candidates
                    ]
                    rescored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
                    reranked.append(rescored)
                elapsed = time.perf_counter() - started

                at1, at2 = _score(reranked, items, k1, thr), _score(reranked, items, k2, thr)
                ceiling = _score([p[:depth] for p in pools], items, depth, thr)["recall"]
                rows.append(
                    {
                        "reranker": nickname,
                        "model_id": spec["model_id"],
                        "strategy": f"{label}+rerank",
                        "candidate_depth": depth,
                        f"recall@{k1}": round(at1["recall"], 6),
                        f"recall@{k2}": round(at2["recall"], 6),
                        f"mrr@{k1}": round(at1["mrr"], 6),
                        "pool_ceiling_recall": round(ceiling, 6),
                        "headroom_left": round(ceiling - at1["recall"], 6),
                        "wall_s_uncached": round(elapsed, 2),
                    }
                )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=["fusion", "rerank", "both"], default="both")
    parser.add_argument("--split", default="dev", help="dev only; anything else is refused")
    parser.add_argument("--rrf-k", type=int, default=60, help="for --stage rerank")
    parser.add_argument("--pool-depth", type=int, default=50, help="for --stage rerank")
    parser.add_argument(
        "--rerankers",
        nargs="+",
        choices=sorted(RERANKER_CANDIDATES),
        default=sorted(RERANKER_CANDIDATES),
        help="which pinned rerankers to compare",
    )
    parser.add_argument("--out-dir", default="tuning")
    parser.add_argument("--log-format", choices=["json", "console"], default="console")
    args = parser.parse_args()

    configure_logging(fmt=args.log_format)
    base = load_base()

    try:
        items = load_dev_items(base, args.split)
    except TestSplitRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    print(f"Dev items scored for retrieval: {len(items)}")

    store = build_store(base.store, REPO_ROOT)
    chunks = build_chunks(base)
    if len(chunks) != store.count():
        print(
            f"chunk/index mismatch: {len(chunks):,} chunks vs {store.count():,} indexed. "
            "Rebuild: uv run python scripts/build_index.py --rebuild",
            file=sys.stderr,
        )
        return 1

    dense = DenseRetriever(DenseEmbedder(base.embedding), store)
    bm25 = BM25Index(chunks)

    print(f"Retrieving pools to depth {MAX_POOL} (once)...")
    dense_pools = [dense.retrieve(i.question, MAX_POOL) for i in items]
    sparse_pools = [bm25.search(i.question, MAX_POOL) for i in items]

    report: dict = {
        "generated_at": datetime.now(UTC).isoformat(),
        "split": "dev",
        "items": len(items),
        "note": (
            "Dev-split sweep for knob selection. NOT a result: no config hash, no "
            "per-item records, no confidence intervals. Test-split numbers come from "
            "scripts/run_arm.py after these knobs are pinned into the arm configs."
        ),
        "embedding": {"model_id": base.embedding.model_id, "revision": base.embedding.revision},
    }

    if args.stage in {"fusion", "both"}:
        print("\n=== fusion sweep ===")
        rows = sweep_fusion(dense_pools, sparse_pools, items, base)
        report["fusion"] = rows
        for r in sorted(rows, key=lambda r: -r[f"recall@{base.eval.k_primary}"])[:10]:
            print(f"  {r['strategy']:<10} rrf_k={r['rrf_k']} depth={r['pool_depth']} -> {r}")

    if args.stage in {"rerank", "both"}:
        print(f"\n=== rerank sweep (rrf_k={args.rrf_k}, pool_depth={args.pool_depth}) ===")
        rows = sweep_rerank(
            dense_pools, sparse_pools, items, base, args.rrf_k, args.pool_depth, args.rerankers
        )
        report["rerank"] = rows
        report["rerank_fixed"] = {"rrf_k": args.rrf_k, "pool_depth": args.pool_depth}
        report["rerankers_compared"] = {
            n: {**RERANKER_CANDIDATES[n], "max_length": base.reranker.max_length}
            for n in args.rerankers
        }
        for r in rows:
            print(f"  {r}")

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = out_dir / f"dev_sweep_{stamp}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
