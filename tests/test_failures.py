"""M7 failure-tagging tests.

Mostly about precedence. Most misses satisfy several tag definitions at once,
so the order they are tried in decides what the report says -- and a report
that calls every version confusion "ranked_out" hides the one pattern that
points at a concrete fix.
"""

from __future__ import annotations

from src.eval.dataset import EvalItem, GoldSpan
from src.eval.failures import counts, doc_family, tag_miss, tag_run
from src.ingest.chunker import Chunk

DOC = "alk-10k-fy2022"


def chunk(doc: str, start: int, end: int) -> Chunk:
    return Chunk(
        chunk_id=f"{doc}::{start:06d}", doc_id=doc, start=start, end=end, text="x" * (end - start)
    )


def span(doc: str = DOC, start: int = 100, end: int = 150) -> GoldSpan:
    return GoldSpan(doc_id=doc, start=start, end=end)


def item(spans, sufficient="any", question="what was the fuel expense", distractors=None):
    return EvalItem(
        id="q-1",
        question=question,
        answer="a",
        type="lookup",
        gold_spans=spans,
        sufficient=sufficient,
        known_distractors=distractors or [],
        eval_set_version="test",
    )


def ret(doc: str, start: int, end: int, rank: int) -> dict:
    return {"rank": rank, "chunk_id": f"{doc}::{start}", "doc_id": doc, "start": start, "end": end}


# Wide chunks so chunk_truncation never fires by accident and masks the tag
# actually under test. Covers both span positions used below (100 and 5000).
COVERING = [
    chunk(DOC, 0, 1000),
    chunk(DOC, 4000, 6000),
    chunk("alk-10k-fy2021", 0, 1000),
    chunk("jblu-10k-fy2022", 0, 1000),
]


def test_doc_family_ignores_fiscal_year():
    assert doc_family("alk-10k-fy2022") == doc_family("alk-10k-fy2019") == "alk"
    assert doc_family("jblu-10k-fy2022") == "jblu"
    assert doc_family("not-a-doc-id") is None


def test_chunk_truncation_when_no_chunk_covers_the_span():
    # Chunks split exactly through the span at 100..150.
    chunks = [chunk(DOC, 0, 120), chunk(DOC, 120, 400)]
    m = tag_miss(item([span()]), [], 5, chunks, 0.5)
    assert m.tag == "chunk_truncation"


def test_truncation_outranks_everything_else():
    """An unretrievable label cannot be explained by ranking."""
    chunks = [chunk(DOC, 0, 120), chunk(DOC, 120, 400)]
    retrieved = [ret("alk-10k-fy2021", 0, 1000, 1)]  # would look like version confusion
    assert tag_miss(item([span()]), retrieved, 5, chunks, 0.5).tag == "chunk_truncation"


def test_multi_passage_shortfall_when_some_spans_found():
    spans = [span(start=100, end=150), span(start=5000, end=5050)]
    retrieved = [ret(DOC, 0, 1000, 1)]  # covers the first span only
    m = tag_miss(item(spans, sufficient="all"), retrieved, 5, COVERING, 0.5)
    assert m.tag == "multi_passage_shortfall"
    assert "1 of 2" in m.detail


def test_no_shortfall_tag_when_none_were_found():
    """Zero of two is a total miss, not a partial success."""
    spans = [span(start=100, end=150), span(start=5000, end=5050)]
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    assert tag_miss(item(spans, sufficient="all"), retrieved, 5, COVERING, 0.5).tag != (
        "multi_passage_shortfall"
    )


def test_ranked_out_when_gold_is_in_the_pool_below_k():
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, i) for i in range(1, 6)]
    retrieved.append(ret(DOC, 0, 1000, 9))  # gold at rank 9, k=5
    m = tag_miss(item([span()]), retrieved, 5, COVERING, 0.5)
    assert m.tag == "ranked_out"
    assert "rank 9" in m.detail


def test_version_confusion_beats_generic_miss():
    """Right carrier, wrong fiscal year."""
    retrieved = [ret("alk-10k-fy2021", 0, 1000, 1)]
    m = tag_miss(item([span()]), retrieved, 5, COVERING, 0.5)
    assert m.tag == "version_confusion"
    assert "alk-10k-fy2021" in m.detail


def test_version_confusion_is_checked_before_ranked_out():
    """Most version confusions are ALSO ranked out. Reporting them as
    ranked_out would hide the pattern that points at metadata filtering."""
    retrieved = [ret("alk-10k-fy2021", 0, 1000, 1)]
    # Gold is nowhere in the pool at all, so ranked_out cannot apply here;
    # this asserts the wrong-year signal is what surfaces.
    assert tag_miss(item([span()]), retrieved, 5, COVERING, 0.5).tag == "version_confusion"


def test_a_different_carrier_is_not_version_confusion():
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    assert tag_miss(item([span()]), retrieved, 5, COVERING, 0.5).tag != "version_confusion"


def test_distractor_win_when_a_labelled_distractor_ranks_inside_k():
    distractor = GoldSpan(doc_id="jblu-10k-fy2022", start=0, end=1000)
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    m = tag_miss(item([span()], distractors=[distractor]), retrieved, 5, COVERING, 0.5)
    assert m.tag == "distractor_win"


def test_vocabulary_mismatch_on_low_content_word_overlap():
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    m = tag_miss(
        item([span()], question="what did aircraft cost"),
        retrieved,
        5,
        COVERING,
        0.5,
        gold_text="employees hired headcount workforce staffing personnel",
    )
    assert m.tag == "vocabulary_mismatch"


def test_high_overlap_is_not_vocabulary_mismatch():
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    m = tag_miss(
        item([span()], question="what was the fuel expense"),
        retrieved,
        5,
        COVERING,
        0.5,
        gold_text="the fuel expense was 1.2 billion",
    )
    assert m.tag == "bad_label"  # falls through to the residual


def test_bad_label_is_the_residual():
    retrieved = [ret("jblu-10k-fy2022", 0, 1000, 1)]
    assert tag_miss(item([span()]), retrieved, 5, COVERING, 0.5).tag == "bad_label"


def test_tag_run_skips_hits_and_unscored_items():
    items = [
        item([span()]),
        EvalItem(
            id="q-2", question="q", answer="a", type="unanswerable",
            gold_spans=[], eval_set_version="test",
        ),
    ]
    per_item = {
        "q-1": {"metrics": {"recall@5": 1}, "retrieved": []},   # a hit -> no Miss
        "q-2": {"metrics": None, "retrieved": []},
    }
    assert tag_run(items, per_item, 5, COVERING, 0.5) == []


def test_counts_covers_every_tag_even_at_zero():
    """A report that omits empty tags hides that a category was checked."""
    c = counts(tag_run([item([span()])], {"q-1": {"metrics": {"recall@5": 0}, "retrieved": []}},
                       5, COVERING, 0.5))
    assert set(c) == {
        "chunk_truncation", "multi_passage_shortfall", "ranked_out", "version_confusion",
        "distractor_win", "vocabulary_mismatch", "bad_label",
    }
    assert c["chunk_truncation"] == 0
