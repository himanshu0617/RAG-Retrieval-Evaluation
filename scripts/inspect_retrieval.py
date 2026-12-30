#!/usr/bin/env python
"""Look at what retrieval actually returns, in readable form.

The run artifacts are machine-readable by design, which makes them useless for
the question a human actually asks: "did it find the right passage, and if not,
what did it find instead?" This answers that.

    # Ask anything, live, and see the passages that come back
    uv run python scripts/inspect_retrieval.py query "How many planes does Allegiant fly?"

    # Take a drafted candidate or frozen eval item and show whether its gold
    # span is retrieved, at what rank, next to what it lost to
    uv run python scripts/inspect_retrieval.py item c-001

    # Score every candidate at once: how often is the gold span in the top k
    uv run python scripts/inspect_retrieval.py sweep --limit 40

Note on what this is NOT: a convenience viewer, not a metric. The real numbers
come from the eval harness with bootstrap confidence intervals (M5/M6). Nothing
printed here belongs in the README.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.buildset.wizard import load_candidates  # noqa: E402
from src.config import load_base  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.sparse import BM25Index  # noqa: E402
from src.index.store import build_store  # noqa: E402
from src.ingest.pipeline import build_chunks, load_texts  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402

CANDIDATES = REPO_ROOT / "evalset" / "candidates.json"
GREEN, RED, BOLD, DIM, OFF = "\033[32m", "\033[31m", "\033[1m", "\033[2m", "\033[0m"


def _overlaps(chunk, span: dict, threshold: float) -> bool:
    """Same hit rule the resolver will use: >=threshold of the gold span
    covered, or the chunk fully contains it."""
    if chunk.doc_id != span["doc_id"]:
        return False
    overlap = min(chunk.end, span["end"]) - max(chunk.start, span["start"])
    if chunk.start <= span["start"] and chunk.end >= span["end"]:
        return True
    return overlap > 0 and overlap >= threshold * (span["end"] - span["start"])


def _show(scored, gold_spans, threshold, k, show_chars):
    for rank, s in enumerate(scored[:k], start=1):
        hit = any(_overlaps(s.chunk, g, threshold) for g in gold_spans)
        mark = f"{GREEN}HIT {OFF}" if hit else f"{DIM}  . {OFF}"
        print(f"\n {mark} rank {rank:<2} {BOLD}{s.chunk.chunk_id}{OFF}  score {s.score:.4f}")
        body = " ".join(s.chunk.text.split())[:show_chars]
        print(
            textwrap.fill(body, width=96, initial_indent="        ", subsequent_indent="        ")
        )


def _load_retrievers(base):
    embedder = DenseEmbedder(base.embedding)
    store = build_store(base.store, REPO_ROOT)
    if store.count() == 0:
        print("Index is empty. Run: uv run python scripts/build_index.py", file=sys.stderr)
        raise SystemExit(1)
    bm25 = BM25Index(build_chunks(base))
    return embedder, store, bm25


def _query(args) -> int:
    base = load_base()
    embedder, store, bm25 = _load_retrievers(base)

    print(f"\n{BOLD}Question:{OFF} {args.question}\n")
    print(f"{BOLD}--- Dense (arm A: embeddings) ---{OFF}")
    _show(store.search(embedder.encode_query(args.question), args.k), [], 0.5, args.k, args.chars)
    print(f"\n{BOLD}--- BM25 (arm B: keywords) ---{OFF}")
    _show(bm25.search(args.question, args.k), [], 0.5, args.k, args.chars)
    print()
    return 0


def _item(args) -> int:
    base = load_base()
    texts = load_texts(base)
    candidates = {c.candidate_id: c for c in load_candidates(CANDIDATES)}
    cand = candidates.get(args.item_id)
    if cand is None:
        print(f"No candidate {args.item_id!r}. Have {len(candidates)}.", file=sys.stderr)
        return 1

    print(f"\n{BOLD}{cand.candidate_id}{OFF}  type={cand.type}  leakage={cand.leakage:.2f}")
    print(f"\n{BOLD}Q:{OFF} {cand.question}")
    print(f"{BOLD}A:{OFF} {cand.answer}")

    if not cand.gold_spans:
        print(f"\n{DIM}Unanswerable by design -- nothing should be retrievable.{OFF}")
    for span in cand.gold_spans:
        text = texts[span["doc_id"]]
        print(f"\n{BOLD}GOLD{OFF} {span['doc_id']} [{span['start']}:{span['end']}]")
        passage = " ".join(text[span["start"] : span["end"]].split())
        print(
            textwrap.fill(
                passage, width=96, initial_indent="        ", subsequent_indent="        "
            )
        )

    embedder, store, bm25 = _load_retrievers(base)
    threshold = base.eval.overlap_threshold

    print(f"\n{BOLD}--- Dense top-{args.k} ---{OFF}")
    _show(
        store.search(embedder.encode_query(cand.question), args.k),
        cand.gold_spans,
        threshold,
        args.k,
        args.chars,
    )
    print(f"\n{BOLD}--- BM25 top-{args.k} ---{OFF}")
    _show(bm25.search(cand.question, args.k), cand.gold_spans, threshold, args.k, args.chars)
    print()
    return 0


def _sweep(args) -> int:
    """Rough hit-rate over drafted candidates. A sanity check, not a metric."""
    base = load_base()
    candidates = [c for c in load_candidates(CANDIDATES) if c.gold_spans][: args.limit]
    if not candidates:
        print("No candidates with gold spans.", file=sys.stderr)
        return 1

    embedder, store, bm25 = _load_retrievers(base)
    threshold = base.eval.overlap_threshold
    k = args.k

    rows, dense_hits, bm25_hits, either = [], 0, 0, 0
    for cand in candidates:
        d = store.search(embedder.encode_query(cand.question), k)
        b = bm25.search(cand.question, k)
        d_rank = next(
            (
                i
                for i, s in enumerate(d, 1)
                if any(_overlaps(s.chunk, g, threshold) for g in cand.gold_spans)
            ),
            None,
        )
        b_rank = next(
            (
                i
                for i, s in enumerate(b, 1)
                if any(_overlaps(s.chunk, g, threshold) for g in cand.gold_spans)
            ),
            None,
        )
        dense_hits += d_rank is not None
        bm25_hits += b_rank is not None
        either += (d_rank is not None) or (b_rank is not None)
        rows.append((cand, d_rank, b_rank))

    print(f"\n{'id':<8} {'type':<15} {'dense':>6} {'bm25':>6}   question")
    print("-" * 100)
    for cand, d_rank, b_rank in rows:
        fd = f"{GREEN}{d_rank:>6}{OFF}" if d_rank else f"{RED}{'miss':>6}{OFF}"
        fb = f"{GREEN}{b_rank:>6}{OFF}" if b_rank else f"{RED}{'miss':>6}{OFF}"
        print(f"{cand.candidate_id:<8} {cand.type:<15} {fd} {fb}   {cand.question[:58]}")

    n = len(candidates)
    print("-" * 100)
    print(f"\nOver {n} candidates, gold span found in top-{k}:")
    print(f"  dense only : {dense_hits:>3}/{n}  ({dense_hits / n:.0%})")
    print(f"  bm25  only : {bm25_hits:>3}/{n}  ({bm25_hits / n:.0%})")
    print(f"  either     : {either:>3}/{n}  ({either / n:.0%})   <- headroom for fusion")
    print(
        f"\n{DIM}Sanity check only. Real metrics come from the eval harness with "
        f"bootstrap CIs (M5/M6); these are unreviewed candidates on no split.{OFF}\n"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("query", help="ask anything and see what comes back")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--chars", type=int, default=400)

    p = sub.add_parser("item", help="show one candidate, its gold span, and what is retrieved")
    p.add_argument("item_id")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--chars", type=int, default=300)

    p = sub.add_parser("sweep", help="hit rate across many candidates")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--limit", type=int, default=40)

    args = parser.parse_args()
    configure_logging(fmt="console")
    return {"query": _query, "item": _item, "sweep": _sweep}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
