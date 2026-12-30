#!/usr/bin/env python
"""Chroma vs Qdrant parity check (spec M9).

    docker compose --profile qdrant up -d
    uv run python scripts/parity.py --build
    uv run python scripts/parity.py

Section 10: moving Chroma -> Qdrant requires a parity check, not a migration
note. Two things are compared, because they fail differently.

*Retrieval agreement* -- do the two stores return the same chunk ids for the
same query vector? This catches implementation bugs directly: a sign error on
the score, a wrong distance metric, a payload field read back as the wrong
type. Recall@5 can stay identical while the two disagree on individual
results, so agreement is the sharper instrument.

*Recall@5 on the eval set* -- the spec's own bar, and the one that matters to
a user. Reported with the paired bootstrap interval, because "the same" means
"no difference the data can resolve", not "identical to three decimals".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import StoreKind, load_base  # noqa: E402
from src.eval.bootstrap import paired_bootstrap  # noqa: E402
from src.eval.dataset import load_eval_set, load_split, select  # noqa: E402
from src.eval.metrics import score_item  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.store import build_store  # noqa: E402
from src.ingest.pipeline import build_chunks  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--build", action="store_true", help="populate Qdrant from the corpus first")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="runs/parity_report.json")
    args = ap.parse_args()

    configure_logging(fmt="console")
    base = load_base()
    embedder = DenseEmbedder(base.embedding)

    chroma = build_store(base.store, REPO_ROOT)
    qdrant = build_store(base.store.model_copy(update={"kind": StoreKind.qdrant}), REPO_ROOT)

    if args.build:
        chunks = build_chunks(base)
        print(f"Embedding {len(chunks):,} chunks for Qdrant...")
        vectors = embedder.encode_passages([c.text for c in chunks], show_progress=True)
        qdrant.reset()
        qdrant.upsert(chunks, vectors)

    print(f"chroma: {chroma.count():,} chunks   qdrant: {qdrant.count():,} chunks")
    if qdrant.count() == 0:
        print("Qdrant is empty. Start it and populate:\n"
              "    docker compose --profile qdrant up -d\n"
              "    uv run python scripts/parity.py --build", file=sys.stderr)
        return 1
    if chroma.count() != qdrant.count():
        print("MISMATCH: the two stores hold different numbers of chunks.", file=sys.stderr)
        return 1

    items = select(
        load_eval_set(REPO_ROOT / base.eval.eval_set_path),
        load_split(REPO_ROOT / base.eval.split_path),
        args.split,
    )
    items = [i for i in items if i.scored_for_retrieval]
    k = base.eval.k_primary
    thr = base.eval.overlap_threshold

    agree, jaccard, c_scores, q_scores = 0, [], [], []
    for item in items:
        vec = embedder.encode_query(item.question)
        c_hits, q_hits = chroma.search(vec, k), qdrant.search(vec, k)
        c_ids = [s.chunk.chunk_id for s in c_hits]
        q_ids = [s.chunk.chunk_id for s in q_hits]
        agree += int(c_ids == q_ids)
        union = set(c_ids) | set(q_ids)
        jaccard.append(len(set(c_ids) & set(q_ids)) / len(union) if union else 1.0)
        c_scores.append(score_item([s.chunk for s in c_hits], item, k, thr))
        q_scores.append(score_item([s.chunk for s in q_hits], item, k, thr))

    n = len(items)
    c_recall = sum(s.recall for s in c_scores) / n
    q_recall = sum(s.recall for s in q_scores) / n
    cmp = paired_bootstrap(
        c_scores,
        q_scores,
        metric="recall",
        iterations=base.eval.bootstrap_iterations,
        seed=base.eval.bootstrap_seed,
    )

    print(f"\nParity on the {args.split} split, {n} items, k={k}, "
          f"hnsw_ef_search={base.store.hnsw_ef_search}")
    print(f"  identical top-{k} ordering : {agree}/{n} ({agree / n:.1%})")
    print(f"  mean top-{k} Jaccard       : {sum(jaccard) / n:.4f}")
    print(f"  chroma recall@{k}           : {c_recall:.4f}")
    print(f"  qdrant recall@{k}           : {q_recall:.4f}")
    print(f"  paired 95% CI on the difference: [{cmp.ci_low:+.4f}, {cmp.ci_high:+.4f}]")

    passed = not cmp.is_significant
    print(f"\n{'PASS' if passed else 'FAIL'}: recall@{k} "
          f"{'matches' if passed else 'DIFFERS'} within the bootstrap interval.")

    (REPO_ROOT / args.out).write_text(
        json.dumps(
            {
                "split": args.split,
                "items": n,
                "k": k,
                "hnsw_ef_search": base.store.hnsw_ef_search,
                "identical_ordering": agree,
                "identical_ordering_fraction": round(agree / n, 4),
                "mean_jaccard": round(sum(jaccard) / n, 4),
                "chroma_recall": round(c_recall, 4),
                "qdrant_recall": round(q_recall, 4),
                "ci_lower": round(cmp.ci_low, 4),
                "ci_upper": round(cmp.ci_high, 4),
                "passed": passed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
