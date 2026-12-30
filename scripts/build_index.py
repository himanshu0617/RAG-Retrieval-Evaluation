#!/usr/bin/env python
"""Embed the corpus and populate the vector store (spec M3).

    uv run python scripts/build_index.py           # build if empty
    uv run python scripts/build_index.py --rebuild # drop and rebuild

Index construction never happens inside a request path (spec Section 13); it is
always this explicit step.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.index.dense import DenseEmbedder  # noqa: E402
from src.index.store import build_store  # noqa: E402
from src.ingest.pipeline import build_chunks  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rebuild", action="store_true", help="drop the collection first")
    parser.add_argument("--log-format", choices=["json", "console"], default="console")
    args = parser.parse_args()

    configure_logging(fmt=args.log_format)
    base = load_base()

    store = build_store(base.store, REPO_ROOT)
    if args.rebuild:
        print("Dropping existing collection...")
        store.reset()

    if store.count() > 0:
        print(f"Index already holds {store.count():,} chunks. Use --rebuild to replace.")
        return 0

    print("Chunking corpus...")
    chunks = build_chunks(base)
    if not chunks:
        print("No chunks. Run `uv run python scripts/ingest.py render` first.", file=sys.stderr)
        return 1
    print(f"  {len(chunks):,} chunks")

    embedder = DenseEmbedder(base.embedding)
    print(f"Embedding with {base.embedding.model_id} on {base.embedding.device}...")
    started = time.perf_counter()
    vectors = embedder.encode_passages([c.text for c in chunks], show_progress=True)
    elapsed = time.perf_counter() - started
    print(f"  {vectors.shape[0]:,} vectors of dim {vectors.shape[1]} in {elapsed:.1f}s")

    print("Upserting...")
    store.upsert(chunks, vectors)
    print(f"\nIndex ready: {store.count():,} chunks in {base.store.kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
