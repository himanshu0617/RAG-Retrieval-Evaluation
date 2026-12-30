#!/usr/bin/env python
"""Download the pinned models into the local HF cache.

Run during the Docker build so the image is self-contained. Without this the
first request after `docker compose up` silently downloads ~250MB before it
answers, which looks like a hang and makes the first latency reading
meaningless.

Reads the revisions from configs/base.yaml rather than repeating them, so the
image can never be baked with a different revision than the one the config
pins and the run artifacts record.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402


def main() -> int:
    base = load_base()
    from sentence_transformers import CrossEncoder, SentenceTransformer

    print(f"embedding: {base.embedding.model_id} @ {base.embedding.revision[:12]}")
    SentenceTransformer(
        base.embedding.model_id, revision=base.embedding.revision, device="cpu"
    )

    print(f"reranker : {base.reranker.model_id} @ {base.reranker.revision[:12]}")
    CrossEncoder(
        base.reranker.model_id,
        revision=base.reranker.revision,
        device="cpu",
        max_length=base.reranker.max_length,
    )

    print("models cached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
