"""M2 ingest and chunking tests.

The headline test here is ``test_acceptance_every_chunk_slices_back_exactly``,
which is the M2 criterion stated in code: for any chunk, the (doc_id, start,
end) slice of the source returns exactly the chunk text. Everything else
defends the properties that criterion depends on -- determinism of the
rendering, forward progress in the chunker, and no content silently dropped.
"""

from __future__ import annotations

import pytest

from src.config import ChunkerConfig, load_base
from src.ingest.chunker import Chunk, chunk_documents, chunk_text
from src.ingest.loader import html_to_text, normalise_text
from src.ingest.pipeline import build_chunks, load_texts

CFG = ChunkerConfig(max_chars=100, overlap_chars=20)


def _assert_invariant(text: str, chunks: list[Chunk]) -> None:
    for c in chunks:
        assert text[c.start : c.end] == c.text, f"{c.chunk_id} does not slice back"


# --- loader: XBRL and normalisation --------------------------------------


def test_xbrl_header_is_stripped():
    """231KB of hidden tagged facts opens every filing in this corpus. Left in,
    the first chunks of all fifteen documents are meaningless digit runs."""
    html = """
    <html><body>
      <ix:header><ix:hidden>0000766421 2023-12-31 17.4 35 xbrli:shares</ix:hidden></ix:header>
      <p>Alaska Air Group reported record revenue.</p>
    </body></html>
    """
    text = html_to_text(html)
    assert "xbrli:shares" not in text
    assert "0000766421" not in text
    assert "Alaska Air Group reported record revenue." in text


def test_scripts_and_styles_are_stripped():
    html = (
        "<html><body><script>var x=1;</script>"
        "<style>p{color:red}</style><p>Real prose.</p></body></html>"
    )
    text = html_to_text(html)
    assert "var x" not in text and "color:red" not in text
    assert "Real prose." in text


def test_inline_spans_do_not_shatter_sentences():
    """10-K HTML wraps nearly every phrase in its own span. Treating spans as
    block-level would break sentences into fragments and destroy retrieval."""
    html = "<p><span>Fuel </span><span>hedging </span><span>reduced costs.</span></p>"
    assert "Fuel hedging reduced costs." in html_to_text(html)


def test_table_rows_become_separate_lines():
    html = "<table><tr><td>2023</td><td>1,234</td></tr><tr><td>2022</td><td>5,678</td></tr></table>"
    lines = [ln for ln in html_to_text(html).splitlines() if ln.strip()]
    assert any("2023" in ln and "1,234" in ln for ln in lines)
    assert not any("2023" in ln and "2022" in ln for ln in lines)


def test_normalisation_is_idempotent():
    """Applied before offsets are computed, so a second pass must be a no-op or
    the coordinate system would shift under already-labelled gold spans."""
    raw = "A  text\r\n\r\n\r\nwith   junk  \n  whitespaceﬁ"
    once = normalise_text(raw)
    assert normalise_text(once) == once


def test_normalisation_removes_nbsp_and_folds_ligatures():
    text = normalise_text("office ﬁnance")
    assert " " not in text
    assert "finance" in text


def test_no_line_starts_or_ends_with_a_space():
    text = html_to_text("<div><p><span> padded </span></p><p><span> more </span></p></div>")
    for line in text.splitlines():
        assert line == line.strip(), f"un-normalised line: {line!r}"


# --- chunker: the invariant ----------------------------------------------


def test_chunks_slice_back_exactly():
    text = ("Paragraph one about fuel hedging.\n\n" * 20).strip()
    _assert_invariant(text, chunk_text(text, "d", CFG))


def test_chunk_model_rejects_span_text_mismatch():
    """The model refuses to hold a chunk whose span and text disagree, so the
    invariant cannot be broken silently by a future edit."""
    with pytest.raises(ValueError, match="does not match"):
        Chunk(chunk_id="d::0", doc_id="d", start=0, end=10, text="short")


def test_chunk_model_rejects_empty_span():
    with pytest.raises(ValueError, match="invalid span"):
        Chunk(chunk_id="d::0", doc_id="d", start=5, end=5, text="")


# --- chunker: edge cases that could hang or drop content -----------------


def test_empty_and_whitespace_text_produce_no_chunks():
    assert chunk_text("", "d", CFG) == []
    assert chunk_text("   \n\n\t  ", "d", CFG) == []


def test_text_shorter_than_max_chars_is_one_chunk():
    chunks = chunk_text("Short document.", "d", CFG)
    assert len(chunks) == 1
    assert chunks[0].text == "Short document."
    assert (chunks[0].start, chunks[0].end) == (0, 15)


def test_text_with_no_separators_still_terminates():
    """A long unbroken run has no boundary to snap to; the chunker must hard-cut
    rather than search backwards forever."""
    text = "a" * 1000
    chunks = chunk_text(text, "d", CFG)
    assert len(chunks) > 1
    _assert_invariant(text, chunks)


def test_overlap_larger_than_produced_chunk_still_progresses():
    """Without a forward-progress guard, a chunk shorter than the overlap sends
    the cursor backwards and the loop never ends."""
    cfg = ChunkerConfig(max_chars=50, overlap_chars=49)
    text = "word " * 200
    chunks = chunk_text(text, "d", cfg)
    assert len(chunks) > 1
    _assert_invariant(text, chunks)


def test_chunks_never_start_or_end_on_whitespace():
    text = "Alpha.\n\n\n   Beta.\n\n\n   Gamma.   \n\n" * 10
    for c in chunk_text(text, "d", CFG):
        assert not c.text[0].isspace() and not c.text[-1].isspace()


def test_no_non_whitespace_character_is_dropped():
    """Coverage: every character that carries content must fall inside at least
    one chunk, or the corpus silently loses text no retriever can ever find."""
    text = "\n\n".join(f"Paragraph {i} discussing load factor and capacity." for i in range(40))
    chunks = chunk_text(text, "d", CFG)

    covered = bytearray(len(text))
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = 1

    missed = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not missed, f"{len(missed)} content characters uncovered, first at {missed[:5]}"


def test_consecutive_chunks_actually_overlap():
    text = "\n\n".join(f"Paragraph {i} about fleet composition." for i in range(40))
    chunks = chunk_text(text, "d", ChunkerConfig(max_chars=200, overlap_chars=60))
    assert len(chunks) > 2
    assert any(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))


def test_chunk_lengths_respect_max_chars():
    text = "\n\n".join(f"Paragraph {i} about maintenance reserves." for i in range(60))
    for c in chunk_text(text, "d", CFG):
        assert c.length <= CFG.max_chars


def test_chunk_ids_are_unique_and_ordered():
    text = "\n\n".join(f"Para {i}." for i in range(50))
    chunks = chunk_text(text, "d", CFG)
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)
    assert [c.start for c in chunks] == sorted(c.start for c in chunks)


def test_chunking_is_deterministic():
    """Spec Section 2.5: determinism is a precondition for everything else."""
    text = "\n\n".join(f"Paragraph {i} about regional capacity." for i in range(60))
    first = chunk_text(text, "d", CFG)
    second = chunk_text(text, "d", CFG)
    assert [c.model_dump() for c in first] == [c.model_dump() for c in second]


def test_chunk_documents_is_ordered_by_doc_id():
    texts = {"zulu": "Zulu content here.", "alpha": "Alpha content here."}
    assert [c.doc_id for c in chunk_documents(texts, CFG)] == ["alpha", "zulu"]


def test_overlap_helper_measures_shared_characters():
    c = Chunk(chunk_id="d::0", doc_id="d", start=100, end=200, text="x" * 100)
    assert c.overlap_chars(150, 250) == 50
    assert c.overlap_chars(0, 100) == 0
    assert c.overlap_chars(100, 200) == 100


# --- acceptance criterion, against the real corpus -----------------------


@pytest.fixture(scope="module")
def real_corpus():
    base = load_base()
    texts = load_texts(base)
    if not texts:
        pytest.skip("corpus not rendered; run `python scripts/ingest.py render`")
    return base, texts


def test_acceptance_every_chunk_slices_back_exactly(real_corpus):
    """M2 acceptance criterion, over the whole corpus."""
    base, texts = real_corpus
    chunks = build_chunks(base)
    assert chunks, "no chunks produced"

    for c in chunks:
        assert texts[c.doc_id][c.start : c.end] == c.text, f"{c.chunk_id} drifted"


def test_real_corpus_chunk_count_is_within_spec_target(real_corpus):
    base, _ = real_corpus
    assert 2_000 <= len(build_chunks(base)) <= 10_000


def test_real_corpus_has_no_xbrl_residue(real_corpus):
    _, texts = real_corpus
    for doc_id, text in texts.items():
        head = text[:2000]
        assert "xbrli:" not in head, f"{doc_id} still carries XBRL namespace text"
        assert "iso4217:" not in head, f"{doc_id} still carries XBRL units"


def test_real_corpus_rendering_is_deterministic(real_corpus):
    """Re-rendering must reproduce identical bytes, or previously labelled gold
    spans silently point at different text."""
    from pathlib import Path

    from src.config import REPO_ROOT
    from src.ingest.loader import load_document

    base, texts = real_corpus
    raw_dir = REPO_ROOT / base.corpus.raw_dir
    if not raw_dir.exists():
        pytest.skip("raw corpus absent")

    for doc_id in sorted(texts)[:3]:  # three is enough; rendering is not cheap
        raw = next(raw_dir.glob(f"{doc_id}.htm*"), None)
        if raw is None:
            pytest.skip(f"raw file for {doc_id} absent")
        assert load_document(Path(raw)) == texts[doc_id], f"{doc_id} re-rendered differently"
