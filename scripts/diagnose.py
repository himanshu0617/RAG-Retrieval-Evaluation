#!/usr/bin/env python
"""Label-free corpus diagnostics (spec M10).

    uv run python scripts/diagnose.py
    uv run python scripts/diagnose.py --queries my_questions.txt --sample 40

Runs on any corpus with no labels and no gold spans. Queries are not labels,
so supplying them is allowed; without --queries, pseudo-queries are derived
deterministically from the corpus itself, which keeps the tool usable on a
directory of documents and nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base, load_resolved  # noqa: E402
from src.diagnose.report import (  # noqa: E402
    Diagnosis,
    arm_disagreement,
    chunk_stats,
    near_duplicate_density,
    proxy_relevance,
    recommend,
    vocabulary_overlap,
)
from src.eval.runner import build_retriever  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.store import build_store  # noqa: E402
from src.ingest.chunker import Chunk  # noqa: E402
from src.ingest.pipeline import build_chunks  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402


def pseudo_queries(chunks: list[Chunk], n: int, seed: int = 0) -> list[str]:
    """Derive stand-in queries from the corpus when none are supplied.

    The first substantial sentence of a sampled chunk is a crude but honest
    stand-in: it is real corpus language, needs no model and no labels, and is
    reproducible from a seed. It is NOT a substitute for real user questions,
    and the report says so.
    """
    import random

    rng = random.Random(seed)
    picks = rng.sample(chunks, min(n, len(chunks)))
    out = []
    for c in picks:
        for sentence in c.text.split(". "):
            s = sentence.strip()
            if 40 <= len(s) <= 200:
                out.append(s)
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--queries", type=Path, help="one query per line; else derived from corpus")
    ap.add_argument("--sample", type=int, default=30, help="queries to run the arms over")
    ap.add_argument("--baseline", default="configs/arms/a_dense.yaml")
    ap.add_argument("--treatment", default="configs/arms/d_fusion_rerank.yaml")
    ap.add_argument("--out", default="runs/diagnose_report.json")
    args = ap.parse_args()

    configure_logging(fmt="console")
    base = load_base()
    chunks = build_chunks(base)
    store = build_store(base.store, REPO_ROOT)
    embedder = DenseEmbedder(base.embedding)

    d = Diagnosis()
    d.chunks = chunk_stats(chunks)
    print(f"Corpus: {d.chunks['count']:,} chunks across {d.chunks['documents']} documents")
    print(f"  chars p50 {d.chunks['chars_p50']}  p95 {d.chunks['chars_p95']}")

    if args.queries:
        queries = [q.strip() for q in args.queries.read_text().splitlines() if q.strip()]
        source = str(args.queries)
    else:
        queries = pseudo_queries(chunks, args.sample)
        source = "derived from corpus (NOT real user questions)"
    queries = queries[: args.sample]
    print(f"Queries: {len(queries)} ({source})")

    print("Embedding corpus for duplicate density...")
    vectors = embedder.encode_passages([c.text for c in chunks])
    d.duplicates = near_duplicate_density(vectors)
    print(f"  near-duplicate density {d.duplicates['density']:.1%} "
          f"(>= {d.duplicates['threshold']} cosine)")

    k = base.eval.k_primary
    results: dict[str, list[list[Chunk]]] = {}
    for label, arm_path in (("baseline", args.baseline), ("treatment", args.treatment)):
        cfg = load_resolved(arm_path)
        retriever = build_retriever(cfg, embedder, store, chunks)
        retriever.retrieve("warmup", cfg.arm.candidate_depth)  # keep timing honest
        hits, elapsed = [], []
        for q in queries:
            t0 = time.perf_counter()
            scored = retriever.retrieve(q, cfg.arm.candidate_depth)
            elapsed.append((time.perf_counter() - t0) * 1000.0)
            hits.append([s.chunk for s in scored])
        results[label] = hits
        elapsed.sort()
        d.latency[cfg.arm.name] = {
            "p50_ms": round(elapsed[len(elapsed) // 2], 1),
            "p95_ms": round(elapsed[min(len(elapsed) - 1, int(0.95 * len(elapsed)))], 1),
        }
        print(f"  {cfg.arm.name}: p50 {d.latency[cfg.arm.name]['p50_ms']}ms")

    d.vocabulary = vocabulary_overlap(queries, [h[:k] for h in results["baseline"]])
    print(f"  query-document vocabulary overlap {d.vocabulary['mean_overlap']:.1%}")

    d.disagreement = arm_disagreement(results["baseline"], results["treatment"], k)
    print(f"  arms differ on {d.disagreement['changed_fraction']:.1%} of queries at k={k}")

    # Proxy relevance: the treatment's own top-1 score, labelled as a proxy.
    top1 = [h[0] for h in results["treatment"] if h]
    if top1:
        from src.retrieve.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(base.reranker)
        scores = [
            reranker.score(q, [c.text])[0]
            for q, c in zip(queries[: len(top1)], top1, strict=False)
        ]
        d.proxy_relevance = proxy_relevance(scores)

    d.recommendation = recommend(d)

    dest = REPO_ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(d.as_dict(), indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print("RECOMMENDATION")
    print("=" * 72)
    print(d.recommendation)
    print(f"\nWrote {dest.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
