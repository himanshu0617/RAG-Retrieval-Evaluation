"""Chunking that preserves exact source character spans.

The invariant this module exists to guarantee, and which M2's acceptance
criterion states directly:

    read_document_text(text_dir, chunk.doc_id)[chunk.start:chunk.end] == chunk.text

for every chunk, exactly -- not modulo whitespace, not modulo normalisation.

It is load-bearing because gold labels in the eval set are character spans, not
chunk ids (spec M2). The resolver decides whether a retrieved chunk "hit" a gold
span by comparing character ranges, so if a chunk's recorded span drifts from
its text by even a few characters, every retrieval metric in the project is
quietly measuring the wrong thing.

The practical consequence for the implementation: a chunk's text is never
transformed after slicing. Where trimming is wanted -- and it is, because
chunks should not begin with blank lines -- the *offsets* move and the text is
re-sliced from them, rather than the text being stripped and the offsets left
behind.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator

from src.config import ChunkerConfig

# Boundaries to break on, best first. Paragraph breaks make the cleanest chunks;
# a hard mid-word cut is the last resort.
_SEPARATORS = ("\n\n", "\n", ". ", "; ", ", ", " ")

# How far back from the window edge a boundary search may reach. Without a
# floor, a document with one 1800-character unbroken run would produce a stream
# of tiny chunks as the search kept retreating to an early separator.
_MIN_BOUNDARY_FRACTION = 0.5


class Chunk(BaseModel):
    """A retrievable span of one document.

    ``start``/``end`` index the rendered text at ``corpus/text/<doc_id>.txt``,
    which is the coordinate system for gold spans too.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str

    @model_validator(mode="after")
    def _span_matches_text(self) -> Chunk:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"{self.chunk_id}: invalid span [{self.start}, {self.end})")
        if len(self.text) != self.end - self.start:
            raise ValueError(
                f"{self.chunk_id}: text length {len(self.text)} does not match "
                f"span width {self.end - self.start}"
            )
        return self

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlap_chars(self, start: int, end: int) -> int:
        """Characters shared with another span. Used by the resolver."""
        return max(0, min(self.end, end) - max(self.start, start))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Move the span edges inward past whitespace.

    Offsets move; text is never stripped. That is what keeps the invariant.
    """
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _find_boundary(text: str, start: int, hard_end: int) -> int:
    """Best split point at or before ``hard_end``, preferring larger structures."""
    floor = start + int((hard_end - start) * _MIN_BOUNDARY_FRACTION)

    for separator in _SEPARATORS:
        found = text.rfind(separator, floor, hard_end)
        if found != -1:
            # Split after the separator so it stays with the preceding chunk
            # and the next chunk starts on real content.
            return found + len(separator)

    return hard_end  # no usable boundary: hard cut


def chunk_text(text: str, doc_id: str, config: ChunkerConfig) -> list[Chunk]:
    """Split one rendered document into overlapping, offset-tracked chunks."""
    chunks: list[Chunk] = []
    if not text.strip():
        return chunks

    pos = 0
    total = len(text)

    while pos < total:
        hard_end = min(pos + config.max_chars, total)
        split = hard_end if hard_end == total else _find_boundary(text, pos, hard_end)

        start, end = _trim_span(text, pos, split)
        if end > start:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{len(chunks):05d}",
                    doc_id=doc_id,
                    start=start,
                    end=end,
                    # Sliced from the offsets, never stripped afterwards.
                    text=text[start:end],
                )
            )

        if split >= total:
            break

        next_pos = split - config.overlap_chars
        # Guarantee forward progress. Without this, a chunk shorter than the
        # overlap would send pos backwards and loop forever.
        pos = max(next_pos, pos + 1)

    return chunks


def chunk_documents(
    texts: dict[str, str],
    config: ChunkerConfig,
) -> list[Chunk]:
    """Chunk several documents. Sorted by doc_id so ordering is deterministic."""
    out: list[Chunk] = []
    for doc_id in sorted(texts):
        out.extend(chunk_text(texts[doc_id], doc_id, config))
    return out
