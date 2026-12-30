"""Minimal .env loader.

Deliberately not python-dotenv: the need is a dozen lines and a dependency
carried into the Docker image is a dependency to keep pinned and audited.
Values already present in the real environment always win, so an explicit
export can override the file.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config import REPO_ROOT


def load_dotenv(path: Path | str = REPO_ROOT / ".env", override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE pairs from a .env file into os.environ."""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.exists():
        return loaded

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = value
    return loaded
