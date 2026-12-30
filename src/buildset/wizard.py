"""Guided eval-set builder (spec Section 8).

The single biggest threat to this project is an eval set that makes retrieval
trivially easy. If an LLM writes questions straight from chunks it reuses the
chunk's wording, every arm scores above 0.9, and the set measures paraphrase
distance instead of retrieval. Four mechanisms here exist to stop that:

1. **Stratified sampling.** Passages are drawn across documents, position bands
   and fiscal years -- never uniformly at random from chunks, which would
   over-sample whichever document happens to be longest.
2. **Drafting prompts that push away from the passage's wording**, instructing
   the model to use the vocabulary a user would bring and to avoid rare terms
   lifted from the text.
3. **A leakage check** -- stopword-excluded Jaccard overlap between question and
   gold passage. Anything above 0.5 is flagged for rewrite before a human ever
   sees it as acceptable.
4. **A difficulty check** over the finished set: BM25-only recall@5 above 0.85
   means the questions are still too lexical, reported loudly.

Gold spans are sentence-level, not chunk-level. The drafting model must quote
the exact supporting sentence, which is then located in the rendered document
to produce tight character offsets. Labelling whole chunks as gold would make
the task circular -- "retrieve the chunk this question was generated from" --
and would silently inflate every recall number.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.eval.dataset import GoldSpan, QuestionType
from src.index.sparse import content_tokens
from src.ingest.chunker import Chunk
from src.logging_setup import get_logger

log = get_logger(__name__)

# Spec Section 8 target mix.
TARGET_MIX: dict[QuestionType, float] = {
    "lookup": 0.30,
    "paraphrase": 0.20,
    "multi_passage": 0.20,
    "disambiguation": 0.15,
    "negation": 0.05,
    "unanswerable": 0.10,
}

LEAKAGE_THRESHOLD = 0.5
BM25_DIFFICULTY_THRESHOLD = 0.85

# Position bands within a document, a cheap proxy for sections. A 10-K runs
# business -> risk factors -> MD&A -> financials -> notes in roughly this order,
# so banding by offset spreads questions across document structure without
# needing a section parser.
POSITION_BANDS = 5


def leakage_score(question: str, passage: str) -> float:
    """Stopword-excluded Jaccard overlap between question and gold passage.

    High overlap means the question was written *from* the passage's surface
    form, so any lexical retriever finds it trivially and the item measures
    nothing.
    """
    q, p = content_tokens(question), content_tokens(passage)
    if not q or not p:
        return 0.0
    return len(q & p) / len(q | p)


@dataclass
class Candidate:
    """One drafted question awaiting human judgement."""

    candidate_id: str
    type: QuestionType
    question: str
    answer: str
    gold_spans: list[dict[str, Any]]
    known_distractors: list[dict[str, Any]] = field(default_factory=list)
    sufficient: str = "all"
    leakage: float = 0.0
    source_doc_ids: list[str] = field(default_factory=list)
    # Which passages were spent on this candidate, so a resumed run does not
    # redraft from them. Defaulted, so candidate files written before this
    # field existed still load.
    source_chunk_ids: list[str] = field(default_factory=list)
    source_preview: str = ""
    status: str = "pending"  # pending | approved | rejected
    note: str = ""

    @property
    def flagged_for_leakage(self) -> bool:
        return self.leakage > LEAKAGE_THRESHOLD


# --------------------------------------------------------------------------
# Stratified sampling
# --------------------------------------------------------------------------


def _band(chunk: Chunk, doc_length: int) -> int:
    if doc_length <= 0:
        return 0
    return min(POSITION_BANDS - 1, int(chunk.start / doc_length * POSITION_BANDS))


def stratified_sample(
    chunks: list[Chunk],
    texts: dict[str, str],
    n: int,
    seed: int,
    min_chars: int = 600,
) -> list[Chunk]:
    """Sample passages spread across documents and position bands.

    Uniform sampling over chunks would weight documents by length -- JetBlue's
    filings produce ~50% more chunks than Allegiant's, so a uniform draw would
    quietly make the eval set mostly about JetBlue.
    """
    rng = random.Random(seed)
    doc_lengths = {doc_id: len(text) for doc_id, text in texts.items()}

    buckets: dict[tuple[str, int], list[Chunk]] = {}
    for c in chunks:
        if c.length < min_chars:
            continue  # too short to carry a self-contained answer
        buckets.setdefault((c.doc_id, _band(c, doc_lengths.get(c.doc_id, 0))), []).append(c)

    # Order by BAND first, then document. Sorting by document first walks all
    # five bands of filing one before touching filing two, so a 34-passage draw
    # lands in 7 documents instead of all 15 -- which is not stratification.
    #
    # Document order within a band is shuffled rather than alphabetical: when the
    # draw stops part-way through a band, a fixed order hands the remainder to
    # whichever ticker sorts first every time (algt), tilting the eval set
    # toward one airline. Seeded, so the sample stays reproducible.
    keys = sorted(buckets, key=lambda k: (k[1], k[0]))
    by_band: dict[int, list[tuple[str, int]]] = {}
    for key in keys:
        by_band.setdefault(key[1], []).append(key)
    keys = []
    for band in sorted(by_band):
        band_keys = by_band[band]
        rng.shuffle(band_keys)
        keys.extend(band_keys)

    if not keys:
        return []

    # Round-robin across buckets so every document and band contributes before
    # any bucket contributes twice.
    for key in keys:
        rng.shuffle(buckets[key])

    chosen: list[Chunk] = []
    cursor = 0
    while len(chosen) < n:
        progressed = False
        for key in keys:
            if len(chosen) >= n:
                break
            if cursor < len(buckets[key]):
                chosen.append(buckets[key][cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1

    return chosen[:n]


def plan_counts(total: int) -> dict[QuestionType, int]:
    """Convert the target mix into integer counts summing to ``total``."""
    counts = {t: int(total * share) for t, share in TARGET_MIX.items()}
    # Largest-remainder, so the mix stays closest to target rather than the
    # shortfall all landing on whichever type happens to be last.
    remainder = total - sum(counts.values())
    order = sorted(TARGET_MIX, key=lambda t: (total * TARGET_MIX[t]) - counts[t], reverse=True)
    for t in order[:remainder]:
        counts[t] += 1
    return counts


# --------------------------------------------------------------------------
# Locating a quoted span in the source document
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")


def locate_quote(text: str, quote: str) -> tuple[int, int] | None:
    """Find a model-supplied quote in the rendered document.

    Tries exact match first, then a whitespace-insensitive match -- models
    reflow line breaks when quoting, and rejecting every such quote would throw
    away most drafts for a cosmetic reason. Returns None if the quote cannot be
    found, which marks the candidate unusable rather than guessing a span.
    """
    quote = quote.strip().strip('"').strip("'")
    if not quote:
        return None

    idx = text.find(quote)
    if idx != -1:
        return idx, idx + len(quote)

    # Whitespace-insensitive: escape each token, then join with \s+ so any run
    # of whitespace in the quote matches any run in the source. Escaping the
    # whole string first and substituting afterwards does not work -- re.escape
    # escapes the spaces, so the whitespace pattern no longer matches them.
    tokens = [re.escape(tok) for tok in _WS.split(quote.strip()) if tok]
    if not tokens:
        return None
    match = re.search(r"\s+".join(tokens), text)
    if match:
        return match.start(), match.end()
    return None


def span_from_quote(doc_id: str, text: str, quote: str) -> GoldSpan | None:
    found = locate_quote(text, quote)
    if found is None:
        return None
    start, end = found
    return GoldSpan(doc_id=doc_id, start=start, end=end)


# --------------------------------------------------------------------------
# Candidate persistence
# --------------------------------------------------------------------------


def save_candidates(path: Path, candidates: list[Candidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(c) for c in candidates], fh, indent=2, sort_keys=True)
        fh.write("\n")


def load_candidates(path: Path) -> list[Candidate]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [Candidate(**row) for row in json.load(fh)]


# --------------------------------------------------------------------------
# Split generation
# --------------------------------------------------------------------------


def make_split(
    item_ids_by_type: dict[str, list[str]],
    dev_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Stratified dev/test assignment.

    Committed as a file, never regenerated from a seed at run time (spec
    Section 9): the test split must be the same set of questions for every arm,
    forever, and a seed makes that dependent on library version and iteration
    order.
    """
    rng = random.Random(seed)
    dev: list[str] = []
    test: list[str] = []

    for qtype in sorted(item_ids_by_type):
        ids = sorted(item_ids_by_type[qtype])
        rng.shuffle(ids)
        n_dev = max(1, round(len(ids) * dev_fraction)) if ids else 0
        dev.extend(ids[:n_dev])
        test.extend(ids[n_dev:])

    return sorted(dev), sorted(test)


# --------------------------------------------------------------------------
# Drafting orchestration
# --------------------------------------------------------------------------

_DOC_ID = re.compile(r"^(?P<ticker>[a-z]+)-10k-fy(?P<year>\d{4})$")


def parse_doc_id(doc_id: str) -> tuple[str, int] | None:
    m = _DOC_ID.match(doc_id)
    return (m.group("ticker"), int(m.group("year"))) if m else None


def pick_near_duplicate(
    target: Chunk,
    neighbours: list[Chunk],
) -> Chunk | None:
    """Choose the best near-duplicate for a disambiguation item.

    Preference order: same company, different fiscal year -- that is
    version_confusion, the failure mode this corpus was chosen to exercise.
    Failing that, a different company, which is distractor_win. A neighbour
    from the same document is useless as a distractor and is skipped.
    """
    target_parsed = parse_doc_id(target.doc_id)
    same_company_other_year: list[Chunk] = []
    other_company: list[Chunk] = []

    for c in neighbours:
        if c.doc_id == target.doc_id:
            continue
        parsed = parse_doc_id(c.doc_id)
        if target_parsed and parsed and parsed[0] == target_parsed[0]:
            same_company_other_year.append(c)
        else:
            other_company.append(c)

    if same_company_other_year:
        return same_company_other_year[0]
    return other_company[0] if other_company else None


def build_candidate(
    candidate_id: str,
    qtype: QuestionType,
    drafted: dict[str, Any],
    passages: list[Chunk],
    texts: dict[str, str],
    distractor: Chunk | None = None,
) -> Candidate | None:
    """Turn a model draft into a Candidate with located gold spans.

    Returns None when a quote cannot be found in the source document. That is
    a hard reject, not something to paper over: a gold span guessed rather than
    located would quietly corrupt every recall number computed against it.
    """
    question = str(drafted["question"]).strip()
    answer = str(drafted["answer"]).strip()

    if qtype == "unanswerable":
        return Candidate(
            candidate_id=candidate_id,
            type=qtype,
            question=question,
            answer=answer,
            gold_spans=[],
            sufficient="all",
            leakage=0.0,
            source_doc_ids=[],
            source_preview="(no supporting passage -- unanswerable by design)",
        )

    quotes = drafted.get("quotes") or [drafted.get("quote", "")]
    if len(quotes) < len(passages):
        quotes = list(quotes) + [""] * (len(passages) - len(quotes))

    spans: list[GoldSpan] = []
    for passage, quote in zip(passages, quotes, strict=False):
        span = span_from_quote(passage.doc_id, texts[passage.doc_id], str(quote))
        if span is None:
            log.warning(
                "quote_not_located",
                candidate_id=candidate_id,
                doc_id=passage.doc_id,
                quote=str(quote)[:90],
            )
            return None
        spans.append(span)

    if not spans:
        return None

    gold_text = " ".join(texts[s.doc_id][s.start : s.end] for s in spans)
    distractor_spans: list[dict[str, Any]] = []
    if distractor is not None:
        distractor_spans.append(
            {"doc_id": distractor.doc_id, "start": distractor.start, "end": distractor.end}
        )

    return Candidate(
        candidate_id=candidate_id,
        type=qtype,
        question=question,
        answer=answer,
        source_chunk_ids=[p.chunk_id for p in passages],
        gold_spans=[s.model_dump() for s in spans],
        known_distractors=distractor_spans,
        # Multi-passage items need every span; single-span items are unambiguous
        # either way, but "any" states the intent plainly.
        sufficient="all" if len(spans) > 1 else "any",
        leakage=round(leakage_score(question, gold_text), 4),
        source_doc_ids=[s.doc_id for s in spans],
        source_preview=gold_text[:400],
    )
