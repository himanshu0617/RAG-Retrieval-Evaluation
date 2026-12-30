# Live SEC corpus — 2026-12-29

This directory is a separately versioned corpus created from live SEC EDGAR
HTML retrieved on 2026-12-29. It does not replace or modify
[`corpus/manifest.json`](../manifest.json).

## Dataset identity

- Dataset version: `live-20261229`
- Manifest version: `2.0`
- Corpus ID: `airlines-10k-fy2019-2023-live-20261229`
- Source: SEC EDGAR live HTML at the exact accession URLs in the original
  manifest
- Retrieval window: 2026-12-29T08:05:26Z through 2026-12-29T08:05:40Z
- Original manifest: [`corpus/manifest.json`](../manifest.json)
- New manifest: [`manifest.json`](manifest.json)
- Raw files: [`raw/`](raw/)

The new manifest records source URLs, retrieval timestamps, byte counts and
SHA-256 digests for the live files. The original manifest remains unchanged.

## Differences from the original manifest

The original manifest was fetched on 2026-09-21. The live retrieval was
performed on 2026-12-29.

- All 15 live responses returned HTTP 200 with `Content-Type: text/html`.
- All 15 live files contain XBRL/XML HTML and end with `</html>` plus a newline.
- All 15 live SHA-256 hashes differ from the original manifest hashes.
- Every live file is exactly 7 bytes smaller than its original manifest byte
  count.
- The live `Last-Modified` values remain the original filing dates, from 2020
  through 2024.
- The live responses expose current S3 `x-amz-version-id` values.
- The original manifest does not record S3 version IDs or an old source
  version identifier.

## Download-process investigation

The downloader uses `httpx.Response.content`, which returns decoded HTTP
content. The live retrieval was also repeated with `Accept-Encoding: identity`.

For the representative ALK FY2019 filing:

- Identity response: 4,462,426 bytes, SHA-256
  `3007f5a1af8f1222b1a2d7b5186d6fab19a708ca0bea605101d644f10071a16b`
- Gzip request, decoded response: 4,462,426 bytes, identical SHA-256
- Decoded gzip content was byte-for-byte equal to identity content.

Thus HTTP gzip/deflate decoding does not explain the mismatch. The current
downloader's identity and gzip-decoded content are the same.

## SEC change versus source-version uncertainty

The current live URL is the same accession URL recorded by the original
manifest. The original manifest records a SHA-256 and byte count, but it does
not record an S3 version ID. The old source version cannot be retrieved from
the manifest alone.

The investigation therefore proves:

1. Current live bytes differ from the original manifest hashes.
2. The live files are valid HTML/XBRL responses.
3. HTTP decompression is not the cause.
4. The exact old source version cannot be recovered from the original manifest.

It does **not** prove whether:

- SEC replaced the object at the same accession URL between September and
  December while preserving the filing-date `Last-Modified`, or
- The original manifest hash came from a different source version through an
  undocumented prior download process.

The 7-byte systematic size delta is also unexplained. It may reflect a source
version difference or an old manifest byte-count issue; it is not evidence that
the current live files are corrupt.

No evaluation index was built from this live corpus. Build only after the
dataset version is explicitly selected and corpus integrity has been verified
against this manifest.
