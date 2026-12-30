"""Put the repo root on sys.path for the test suite.

This package is imported as ``src.*`` (spec Section 4 puts config.py, ingest/,
retrieve/ and the rest directly under ``src/``), which means the importable
package name is literally ``src`` and the directory that must be on sys.path is
the repo root.

Relying on the editable install to supply that turned out to be fragile -- the
.pth this venv generated is not picked up by site processing -- and it would in
any case require every reader to `uv sync` before they could run the tests.
Pinning it here makes `pytest` work from a fresh clone regardless of install
state, which is the behaviour the M1 acceptance criterion assumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
