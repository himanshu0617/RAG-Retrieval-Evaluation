"""Ingest pipeline: raw filings -> rendered text -> chunks.

Chunks are recomputed rather than cached. Chunking is deterministic, so a cache
would buy a few seconds of CPU in exchange for a class of staleness bug where
the index, the eval set and the resolver disagree about what chunk 00042 is.
That is not a trade worth making in a project whose entire output is
measurements.
"""

from __future__ import annotations

from pathlib import Path

from src.config import REPO_ROOT, BaseConfig
from src.ingest.chunker import Chunk, chunk_documents
from src.ingest.loader import load_corpus_texts, render_corpus


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def render(base: BaseConfig) -> dict[str, Path]:
    """Render every raw filing to canonical text."""
    return render_corpus(_resolve(base.corpus.raw_dir), _resolve(base.corpus.text_dir))


def load_texts(base: BaseConfig) -> dict[str, str]:
    return load_corpus_texts(_resolve(base.corpus.text_dir))


def build_chunks(base: BaseConfig) -> list[Chunk]:
    """Rendered text -> chunks. The single source of chunk identity."""
    return chunk_documents(load_texts(base), base.chunker)
