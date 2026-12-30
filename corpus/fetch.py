#!/usr/bin/env python
"""Reproducible corpus fetch (spec M1).

    python corpus/fetch.py discover   # query EDGAR, pin filings into manifest.json
    python corpus/fetch.py fetch      # download exactly what the manifest pins
    python corpus/fetch.py verify     # re-checksum on-disk files, no network

``discover`` is run once by the maintainer and its output committed. Everyone
else runs ``fetch``, which reads the manifest and nothing else -- that is what
makes the corpus reproducible from the manifest alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.env import load_dotenv  # noqa: E402
from src.ingest.corpus import discover, fetch, verify  # noqa: E402
from src.ingest.edgar import (  # noqa: E402
    CorpusManifest,
    EdgarClient,
    MissingUserAgentError,
)
from src.logging_setup import configure_logging  # noqa: E402

STATUS_GLYPH = {
    "downloaded": "+",
    "cached": "=",
    "checksum_mismatch": "!",
    "missing": "?",
}


def _report(outcomes, header: str) -> int:
    print(f"\n{header}")
    print("-" * len(header))
    for o in outcomes:
        glyph = STATUS_GLYPH.get(o.status, "?")
        detail = f"  ({o.detail})" if o.detail else ""
        print(f"  {glyph} {o.doc_id:<22} {o.status}{detail}")

    bad = [o for o in outcomes if o.status in {"checksum_mismatch", "missing"}]
    print(f"\n{len(outcomes) - len(bad)}/{len(outcomes)} documents verified")
    if bad:
        print(f"FAILED: {len(bad)} document(s) did not verify")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["discover", "fetch", "verify"])
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    parser.add_argument("--log-format", choices=["json", "console"], default="console")
    args = parser.parse_args()

    configure_logging(fmt=args.log_format)
    load_dotenv()

    base = load_base()
    manifest_path = REPO_ROOT / base.corpus.manifest_path
    raw_dir = REPO_ROOT / base.corpus.raw_dir

    try:
        if args.command == "discover":
            with EdgarClient() as client:
                manifest = discover(client)
            manifest.save(manifest_path)
            print(f"\nPinned {len(manifest.documents)} filings into {manifest_path}")
            for d in manifest.documents:
                print(f"  {d.doc_id:<22} {d.accession}  {d.primary_document}")
            print("\nNext: python corpus/fetch.py fetch")
            return 0

        if args.command == "fetch":
            manifest = CorpusManifest.load(manifest_path)
            with EdgarClient() as client:
                manifest, outcomes = fetch(manifest, raw_dir, client, force=args.force)
            manifest.save(manifest_path)
            return _report(outcomes, f"Fetched into {raw_dir}")

        manifest = CorpusManifest.load(manifest_path)
        return _report(verify(manifest, raw_dir), f"Verifying {raw_dir} against manifest")

    except MissingUserAgentError as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        print("Run `python corpus/fetch.py discover` first.\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
