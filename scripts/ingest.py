#!/usr/bin/env python
"""Render the corpus to canonical text and report chunk statistics (spec M2).

python scripts/ingest.py render    # raw HTML -> corpus/text/*.txt
python scripts/ingest.py stats     # chunk the rendered text, report shape
python scripts/ingest.py verify    # assert the M2 offset invariant
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.ingest.loader import read_document_text  # noqa: E402
from src.ingest.pipeline import build_chunks, load_texts, render  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402


def _stats(base) -> int:
    chunks = build_chunks(base)
    if not chunks:
        print("No chunks. Run `python scripts/ingest.py render` first.", file=sys.stderr)
        return 1

    lengths = [c.length for c in chunks]
    per_doc = Counter(c.doc_id for c in chunks)

    print(f"\nChunks: {len(chunks):,} across {len(per_doc)} documents")
    print(
        f"  length  min {min(lengths)}  "
        f"median {int(statistics.median(lengths))}  max {max(lengths)}"
    )
    print(f"  config  max_chars {base.chunker.max_chars}  overlap {base.chunker.overlap_chars}")
    print("\nPer document:")
    for doc_id in sorted(per_doc):
        print(f"  {doc_id:<20} {per_doc[doc_id]:>5} chunks")

    target_lo, target_hi = 2_000, 10_000
    verdict = "within" if target_lo <= len(chunks) <= target_hi else "OUTSIDE"
    print(f"\nSpec target 2,000-10,000 chunks: {len(chunks):,} is {verdict} range")
    return 0


def _verify(base) -> int:
    """The M2 acceptance criterion, run over the whole corpus."""
    text_dir = REPO_ROOT / base.corpus.text_dir
    chunks = build_chunks(base)
    if not chunks:
        print("No chunks to verify.", file=sys.stderr)
        return 1

    cache: dict[str, str] = {}
    violations = []
    for c in chunks:
        if c.doc_id not in cache:
            cache[c.doc_id] = read_document_text(text_dir, c.doc_id)
        if cache[c.doc_id][c.start : c.end] != c.text:
            violations.append(c.chunk_id)

    print(f"\nChecked {len(chunks):,} chunks across {len(cache)} documents")
    print("Invariant: source[doc_id][start:end] == chunk.text")
    if violations:
        print(f"FAILED: {len(violations)} violation(s), e.g. {violations[:5]}")
        return 1
    print(f"PASSED: {len(chunks):,}/{len(chunks):,} chunks slice back exactly")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["render", "stats", "verify"])
    parser.add_argument("--log-format", choices=["json", "console"], default="console")
    args = parser.parse_args()

    configure_logging(fmt=args.log_format)
    base = load_base()

    if args.command == "render":
        written = render(base)
        total = sum(len(t) for t in load_texts(base).values())
        print(f"\nRendered {len(written)} documents to {base.corpus.text_dir}")
        print(f"Total text: {total:,} characters")
        print("\nNext: python scripts/ingest.py stats")
        return 0

    if args.command == "stats":
        return _stats(base)

    return _verify(base)


if __name__ == "__main__":
    raise SystemExit(main())
