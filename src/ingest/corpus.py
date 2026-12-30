"""Corpus discovery, fetch and verification.

Corpus choice (spec Section 14): the 10-K annual reports of three peer US
airlines across FY2019-FY2023.

Why this corpus satisfies the spec's requirements:

* *Near-duplicate / versioned content* -- the same company's 10-K is
  substantially rewritten prose year over year, with fleet counts, headcounts,
  route totals and debt figures all shifting. This is the ``version_confusion``
  failure mode in its natural habitat.
* *Distractor passages* -- three carriers in one industry describe fuel
  hedging, load factor and labour agreements in near-identical vocabulary, so a
  retriever must discriminate between companies as well as between years. That
  is the ``distractor_win`` case.
* *Not memorised* -- an embedding model may know what a 10-K is, but not
  Allegiant's FY2021 aircraft count.
* *Stable, redistributable source* -- EDGAR accession URLs are permanent and
  the filings are public records.
* *Shared vocabulary* -- all fifteen documents are the same SEC form, so
  section headings and terms of art recur across every document.

FY2019-FY2023 deliberately straddles COVID, so year-over-year differences are
substantive rather than boilerplate drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.ingest.edgar import (
    EDGAR_LICENCE,
    CorpusManifest,
    DocumentEntry,
    EdgarClient,
    build_document_url,
    sha256_bytes,
    sha256_file,
)
from src.logging_setup import get_logger

log = get_logger(__name__)

CORPUS_ID = "airlines-10k-fy2019-2023"
CORPUS_DESCRIPTION = (
    "Annual reports (SEC Form 10-K) for three peer US airlines -- Alaska Air "
    "Group, JetBlue Airways and Allegiant Travel -- covering fiscal years 2019 "
    "through 2023. Chosen for versioned near-duplicate content across years and "
    "cross-company distractor passages sharing one industry vocabulary."
)

TARGET_TICKERS = ["ALK", "JBLU", "ALGT"]
TARGET_FISCAL_YEARS = [2019, 2020, 2021, 2022, 2023]
TARGET_FORM = "10-K"


@dataclass(frozen=True)
class FetchOutcome:
    doc_id: str
    status: str  # "downloaded" | "cached" | "checksum_mismatch" | "missing"
    detail: str = ""


def _doc_id(ticker: str, fiscal_year: int) -> str:
    return f"{ticker.lower()}-10k-fy{fiscal_year}"


def discover(
    client: EdgarClient,
    tickers: list[str] | None = None,
    fiscal_years: list[int] | None = None,
) -> CorpusManifest:
    """Query EDGAR and pin exact filings into a manifest.

    Run once by the maintainer. The result is committed, and every later fetch
    reads only that file -- so a new filing landing on EDGAR tomorrow cannot
    change what a fresh clone downloads.
    """
    tickers = tickers or TARGET_TICKERS
    fiscal_years = fiscal_years or TARGET_FISCAL_YEARS
    entries: list[DocumentEntry] = []

    for ticker in tickers:
        cik10, company = client.resolve_cik(ticker)
        filings = client.list_filings(cik10, form=TARGET_FORM)
        log.info("discovered_filings", ticker=ticker, cik=cik10, count=len(filings))

        by_year: dict[int, dict[str, str]] = {}
        for filing in filings:
            report_date = filing.get("reportDate") or ""
            if not report_date:
                continue
            year = int(report_date[:4])
            month = int(report_date[5:7])
            # All three carriers use a 31 December year end. If that ever stops
            # being true, fiscal year would no longer equal report-date year and
            # the mapping below would quietly mislabel a document.
            if month != 12:
                log.warning(
                    "non_calendar_fiscal_year",
                    ticker=ticker,
                    report_date=report_date,
                    note="fiscal-year mapping assumes a December year end",
                )
            if year in fiscal_years and year not in by_year:
                by_year[year] = filing

        missing = sorted(set(fiscal_years) - set(by_year))
        if missing:
            raise LookupError(
                f"no {TARGET_FORM} found for {ticker} fiscal years {missing}. "
                "EDGAR's 'recent' block may not reach far enough back."
            )

        for year in sorted(by_year):
            filing = by_year[year]
            entries.append(
                DocumentEntry(
                    doc_id=_doc_id(ticker, year),
                    company=company,
                    ticker=ticker.upper(),
                    cik=cik10,
                    form=filing["form"],
                    fiscal_year=year,
                    period_of_report=filing["reportDate"],
                    filing_date=filing["filingDate"],
                    accession=filing["accessionNumber"],
                    primary_document=filing["primaryDocument"],
                    url=build_document_url(
                        cik10, filing["accessionNumber"], filing["primaryDocument"]
                    ),
                )
            )

    return CorpusManifest(
        corpus_id=CORPUS_ID,
        description=CORPUS_DESCRIPTION,
        licence=EDGAR_LICENCE,
        discovered_at=datetime.now(UTC).isoformat(timespec="seconds"),
        documents=entries,
    )


def fetch(
    manifest: CorpusManifest,
    raw_dir: Path,
    client: EdgarClient,
    force: bool = False,
) -> tuple[CorpusManifest, list[FetchOutcome]]:
    """Download every document pinned in the manifest and record its digest.

    On first run the manifest carries no digests, so whatever EDGAR returns is
    recorded as the reference. On later runs the digest already exists and a
    mismatch is reported rather than silently overwritten -- an upstream
    document changing under a pinned accession number is exactly the kind of
    thing that must be noticed, not absorbed.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    outcomes: list[FetchOutcome] = []
    updated: list[DocumentEntry] = []

    for entry in manifest.documents:
        dest = raw_dir / entry.local_path_name

        if dest.exists() and not force:
            digest = sha256_file(dest)
            if entry.sha256 and digest != entry.sha256:
                outcomes.append(
                    FetchOutcome(
                        entry.doc_id,
                        "checksum_mismatch",
                        f"on disk {digest[:12]} != manifest {entry.sha256[:12]}",
                    )
                )
                updated.append(entry)
                continue
            outcomes.append(FetchOutcome(entry.doc_id, "cached"))
            updated.append(
                entry.model_copy(update={"sha256": digest, "bytes": dest.stat().st_size})
                if not entry.sha256
                else entry
            )
            continue

        log.info("downloading", doc_id=entry.doc_id, url=entry.url)
        payload = client.download(entry.url)
        digest = sha256_bytes(payload)

        if entry.sha256 and digest != entry.sha256:
            outcomes.append(
                FetchOutcome(
                    entry.doc_id,
                    "checksum_mismatch",
                    f"downloaded {digest[:12]} != manifest {entry.sha256[:12]}",
                )
            )
            updated.append(entry)
            continue

        dest.write_bytes(payload)
        outcomes.append(FetchOutcome(entry.doc_id, "downloaded", f"{len(payload):,} bytes"))
        updated.append(
            entry.model_copy(
                update={
                    "sha256": digest,
                    "bytes": len(payload),
                    # The date this digest was first pinned, not the date of the
                    # most recent download. Re-fetching a document whose bytes
                    # still match must leave the manifest byte-identical, or
                    # every clone that runs fetch produces a spurious git diff.
                    "fetched_at": entry.fetched_at
                    or datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
        )

    return manifest.model_copy(update={"documents": updated}), outcomes


def verify(manifest: CorpusManifest, raw_dir: Path) -> list[FetchOutcome]:
    """Check on-disk files against the manifest without touching the network.

    This is the M1 acceptance criterion in executable form.
    """
    outcomes: list[FetchOutcome] = []
    for entry in manifest.documents:
        dest = raw_dir / entry.local_path_name
        if not dest.exists():
            outcomes.append(FetchOutcome(entry.doc_id, "missing", str(dest)))
            continue
        if entry.sha256 is None:
            outcomes.append(FetchOutcome(entry.doc_id, "missing", "no digest in manifest"))
            continue
        digest = sha256_file(dest)
        outcomes.append(
            FetchOutcome(entry.doc_id, "cached")
            if digest == entry.sha256
            else FetchOutcome(
                entry.doc_id,
                "checksum_mismatch",
                f"{digest[:12]} != {entry.sha256[:12]}",
            )
        )
    return outcomes
