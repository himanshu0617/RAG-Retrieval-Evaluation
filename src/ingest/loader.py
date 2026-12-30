"""HTML (inline XBRL) -> plain text, with offsets that mean something.

The spec requires character offsets preserved into "the source document", and
gold labels are character spans. The question is: offsets into *what*?

Not the raw HTML. Slicing raw HTML by a character range returns markup, and the
M2 acceptance criterion -- that ``(doc_id, start, end)`` sliced from the source
returns exactly the chunk text -- could never hold. It would also make labelling
inhuman: an annotator would be selecting spans inside tag soup.

So this module produces a canonical plain-text rendering per document, written
to ``corpus/text/<doc_id>.txt``, and *that* file is the coordinate system.
Every offset in the eval set, in every chunk, and in the resolver refers to it.
The rendering is deterministic, so the coordinate system is stable: re-running
the loader on the same input reproduces the same bytes, and therefore the same
gold spans stay valid.

The inline-XBRL problem
-----------------------
These filings open with an ``<ix:header>`` block -- roughly 231KB of hidden
tagged facts in the FY2023 Alaska filing -- before a single word of prose. Left
in, the opening chunks of all fifteen documents would be meaningless digit runs
that pollute both the BM25 index and the embedding space. It is stripped here.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.logging_setup import get_logger

log = get_logger(__name__)

# Hidden XBRL metadata. Contains no prose -- only tagged facts, references and
# resources -- and dwarfs the readable document if left in.
XBRL_STRIP_TAGS = ("ix:header", "ix:hidden", "ix:references", "ix:resources")

NON_CONTENT_TAGS = ("script", "style", "noscript")

# Tags that end a line. Inline tags are deliberately absent: 10-K HTML wraps
# nearly every phrase in its own <span>, so treating spans as block-level would
# shatter every sentence into fragments.
BLOCK_TAGS = (
    "p",
    "div",
    "br",
    "hr",
    "tr",
    "li",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "section",
    "article",
    "header",
    "footer",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
)

_HORIZONTAL_WS = re.compile(r"[ \t   \f\v]+")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_LEADING_WS = re.compile(r"\n[ \t]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")


def normalise_text(raw: str) -> str:
    """Canonicalise extracted text.

    Applied before offsets are computed, so the result is the coordinate system
    rather than a lossy view of one. NFKC folds the ligatures and full-width
    forms that turn up in filings, which also gives BM25 a consistent surface
    to tokenise.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HORIZONTAL_WS.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _LEADING_WS.sub("\n", text)
    text = _EXCESS_NEWLINES.sub("\n\n", text)
    return text.strip()


def html_to_text(html: str) -> str:
    """Render one filing to canonical plain text."""
    # These filings are XHTML served as .htm. bs4 warns when an HTML parser
    # meets an XML document, but the HTML parser is the right choice: the
    # documents are served, and render, as HTML. Scoped to this call rather
    # than filtered globally, so a genuine parser mismatch elsewhere still
    # surfaces.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    for tag_name in XBRL_STRIP_TAGS + NON_CONTENT_TAGS:
        for element in soup.find_all(tag_name):
            element.decompose()

    # Mark block boundaries before flattening, so paragraphs and table rows do
    # not run together while inline spans still join into whole sentences.
    for element in soup.find_all(BLOCK_TAGS):
        element.insert_before("\n")
        element.insert_after("\n")

    return normalise_text(soup.get_text(" "))


def load_document(raw_path: Path) -> str:
    return html_to_text(raw_path.read_text(encoding="utf-8", errors="ignore"))


def render_corpus(
    raw_dir: Path,
    text_dir: Path,
    doc_ids: list[str] | None = None,
) -> dict[str, Path]:
    """Render every raw filing to canonical text. Returns doc_id -> text path."""
    text_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for raw_path in sorted(raw_dir.glob("*.htm*")):
        doc_id = raw_path.stem
        if doc_ids is not None and doc_id not in doc_ids:
            continue
        text = load_document(raw_path)
        dest = text_dir / f"{doc_id}.txt"
        dest.write_text(text, encoding="utf-8")
        written[doc_id] = dest
        log.info(
            "rendered",
            doc_id=doc_id,
            html_chars=raw_path.stat().st_size,
            text_chars=len(text),
        )

    return written


def read_document_text(text_dir: Path, doc_id: str) -> str:
    """Read a rendered document. This is the coordinate system gold spans and
    chunk offsets both refer to."""
    path = text_dir / f"{doc_id}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"no rendered text for {doc_id!r} at {path}. Run the ingest step first."
        )
    return path.read_text(encoding="utf-8")


def load_corpus_texts(text_dir: Path) -> dict[str, str]:
    """Read every rendered document. Sorted for deterministic iteration."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(text_dir.glob("*.txt"))}
