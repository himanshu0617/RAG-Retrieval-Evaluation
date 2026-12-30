"""SEC EDGAR client and corpus manifest.

The spec's M1 acceptance criterion is that a fresh clone can reproduce the
corpus from ``corpus/manifest.json`` alone, with checksums matching. That rules
out a fetch script that asks EDGAR "give me the latest 10-K for ALK" at run
time -- EDGAR's answer changes the moment a new filing lands, so two clones
would silently build different corpora.

So the fetch is split in two:

``discover``
    Queries EDGAR, resolves tickers to CIKs, finds the 10-K for each requested
    fiscal year, and pins the exact accession number and document URL into the
    manifest. Run once by the maintainer; its output is committed.

``fetch``
    Reads the manifest and nothing else. Downloads exactly the pinned URLs and
    verifies every SHA-256. This is what a fresh clone runs, and it is
    deterministic because the manifest is a file, not a query.

EDGAR's fair-access policy requires a descriptive User-Agent carrying a contact
address on every request, and caps clients at 10 requests/second. Both are
handled here; requests without the header get a 403.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.logging_setup import get_logger

log = get_logger(__name__)

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{document}"

# EDGAR permits 10 requests/second. 0.15s between requests leaves headroom --
# being throttled mid-fetch would produce a partial corpus.
MIN_REQUEST_INTERVAL_S = 0.15

USER_AGENT_PATTERN = re.compile(r"^.+\s+[^@\s]+@[^@\s]+\.[^@\s]+$")


class MissingUserAgentError(RuntimeError):
    """Raised when SEC_USER_AGENT is absent or malformed."""


def resolve_user_agent(explicit: str | None = None) -> str:
    """Return a valid EDGAR User-Agent, or explain precisely what is missing.

    EDGAR answers 403 to requests without a contact address, and the failure is
    opaque if you do not already know the rule -- so catch it here with an
    actionable message rather than letting a 403 surface from deep in a fetch.
    """
    ua = (explicit or os.environ.get("SEC_USER_AGENT") or "").strip()
    if not ua:
        raise MissingUserAgentError(
            "SEC_USER_AGENT is not set. EDGAR requires a contact address on every "
            "request and returns 403 without one. It is not a credential -- there "
            "is nothing to register. Add this line to .env:\n"
            "    SEC_USER_AGENT=Your Name you@example.com"
        )
    if not USER_AGENT_PATTERN.match(ua):
        raise MissingUserAgentError(
            f"SEC_USER_AGENT={ua!r} is malformed. EDGAR expects a name followed by "
            "a contact email, e.g. 'Your Name you@example.com'."
        )
    return ua


# --------------------------------------------------------------------------
# Manifest schema
# --------------------------------------------------------------------------


class Licence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    note: str


class DocumentEntry(BaseModel):
    """One filing, pinned hard enough to re-fetch byte-identically."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    company: str
    ticker: str
    cik: str
    form: str
    fiscal_year: int
    period_of_report: str
    filing_date: str
    accession: str
    primary_document: str
    url: str
    sha256: str | None = None
    bytes: int | None = None
    fetched_at: str | None = None

    @field_validator("sha256")
    @classmethod
    def _valid_digest(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if len(v) != 64 or not all(c in "0123456789abcdef" for c in v):
            raise ValueError(f"not a sha256 hex digest: {v!r}")
        return v

    @property
    def local_path_name(self) -> str:
        suffix = Path(self.primary_document).suffix or ".htm"
        return f"{self.doc_id}{suffix}"


class CorpusManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_version: str = "1.0"
    corpus_id: str
    description: str
    source: str = "SEC EDGAR"
    licence: Licence
    discovered_at: str
    dataset_version: str | None = None
    source_version: str | None = None
    previous_manifest: str | None = None
    retrieved_at: str | None = None
    change_note: str | None = None
    documents: list[DocumentEntry] = Field(default_factory=list)

    def by_doc_id(self) -> dict[str, DocumentEntry]:
        return {d.doc_id: d for d in self.documents}

    @field_validator("documents")
    @classmethod
    def _doc_ids_unique(cls, v: list[DocumentEntry]) -> list[DocumentEntry]:
        ids = [d.doc_id for d in v]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate doc_ids in manifest: {sorted(dupes)}")
        return v

    @classmethod
    def load(cls, path: Path) -> CorpusManifest:
        with path.open("r", encoding="utf-8") as fh:
            return cls.model_validate(json.load(fh))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.model_dump(mode="json"), fh, indent=2, sort_keys=False)
            fh.write("\n")


EDGAR_LICENCE = Licence(
    name="US Government Work / Public Domain (SEC EDGAR)",
    url="https://www.sec.gov/privacy#dissemination",
    note=(
        "Filings disseminated through EDGAR are public records, freely "
        "redistributable. Source documents are not committed to this repo; they "
        "are re-fetched from the pinned URLs in this manifest and verified "
        "against the recorded SHA-256 digests."
    ),
)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# EDGAR client
# --------------------------------------------------------------------------


def build_document_url(cik: str, accession: str, document: str) -> str:
    """Compose an EDGAR archive URL.

    Two spellings of the same identifiers are needed and they are easy to mix
    up: the path segment uses the CIK with leading zeros stripped, while the
    accession number has its dashes removed.
    """
    return ARCHIVE_URL.format(
        cik_int=str(int(cik)),
        accession_nodash=accession.replace("-", ""),
        document=document,
    )


class EdgarClient:
    """Rate-limited EDGAR HTTP client."""

    def __init__(self, user_agent: str | None = None, timeout: float = 30.0) -> None:
        self.user_agent = resolve_user_agent(user_agent)
        self._client = httpx.Client(
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=timeout,
            follow_redirects=True,
        )
        self._last_request_at = 0.0
        # company_tickers.json is a ~1MB file identical for every lookup.
        # Re-fetching it per ticker wastes SEC's bandwidth and our rate budget.
        self._ticker_index: dict[str, tuple[str, str]] | None = None

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < MIN_REQUEST_INTERVAL_S:
            time.sleep(MIN_REQUEST_INTERVAL_S - elapsed)
        self._last_request_at = time.monotonic()

    def get(self, url: str) -> httpx.Response:
        self._throttle()
        response = self._client.get(url)
        if response.status_code == 403:
            raise MissingUserAgentError(
                f"EDGAR returned 403 for {url}. This almost always means the "
                f"User-Agent is not acceptable. Currently sending: {self.user_agent!r}"
            )
        response.raise_for_status()
        return response

    def get_json(self, url: str) -> Any:
        return self.get(url).json()

    # -- discovery ------------------------------------------------------

    def resolve_cik(self, ticker: str) -> tuple[str, str]:
        """Map a ticker to its zero-padded 10-digit CIK and company name.

        The ticker index is fetched once per client and reused.
        """
        if self._ticker_index is None:
            payload = self.get_json(COMPANY_TICKERS_URL)
            self._ticker_index = {
                str(row["ticker"]).upper(): (f"{int(row['cik_str']):010d}", str(row["title"]))
                for row in payload.values()
            }
            log.info("ticker_index_loaded", tickers=len(self._ticker_index))

        try:
            return self._ticker_index[ticker.upper()]
        except KeyError:
            raise LookupError(f"ticker {ticker!r} not found in SEC company_tickers.json") from None

    def list_filings(self, cik10: str, form: str = "10-K") -> list[dict[str, str]]:
        """Return every filing of ``form`` from the submissions endpoint.

        Only the ``recent`` block is read. It holds roughly the last thousand
        filings, which covers a five-year 10-K window comfortably; if a corpus
        ever reaches past it, this needs to follow the older-files pages too.
        """
        payload = self.get_json(SUBMISSIONS_URL.format(cik10=cik10))
        recent = payload["filings"]["recent"]
        columns = [
            "accessionNumber",
            "filingDate",
            "reportDate",
            "form",
            "primaryDocument",
        ]
        rows = [
            dict(zip(columns, values, strict=True))
            for values in zip(*(recent[c] for c in columns), strict=True)
        ]
        return [r for r in rows if r["form"] == form]

    def download(self, url: str) -> bytes:
        return self.get(url).content
