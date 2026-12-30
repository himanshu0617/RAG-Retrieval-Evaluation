#!/usr/bin/env python
"""Verify the pinned Gemini model ids actually work.

Listing is not availability. gemini-2.5-flash appeared in models.list() while
returning 404 "no longer available" on every real call -- a pinned config that
looked fine would have failed mid-ladder, after hours of retrieval work. So
this makes a real generation call against each pinned id.

    uv run python scripts/verify_models.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_base  # noqa: E402
from src.env import load_dotenv  # noqa: E402


def main() -> int:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is not set in .env", file=sys.stderr)
        return 2

    from google import genai
    from google.genai import types

    base = load_base()
    client = genai.Client(api_key=key)
    failures = 0

    for role, cfg in (("generator", base.generator), ("judge", base.judge)):
        try:
            started = time.perf_counter()
            response = client.models.generate_content(
                model=cfg.model_id,
                contents="Reply with exactly one word: ok",
                config=types.GenerateContentConfig(
                    temperature=cfg.temperature,
                    max_output_tokens=cfg.max_output_tokens,
                ),
            )
            elapsed = (time.perf_counter() - started) * 1000
            usage = response.usage_metadata
            print(
                f"  {role:<10} {cfg.model_id:<20} OK  {elapsed:6.0f}ms  "
                f"in={usage.prompt_token_count} out={usage.candidates_token_count} "
                f"thinking={getattr(usage, 'thoughts_token_count', None)}"
            )
        except Exception as exc:  # noqa: BLE001 -- any failure here is fatal
            failures += 1
            print(f"  {role:<10} {cfg.model_id:<20} FAILED: {type(exc).__name__}: {exc}")

    if failures:
        print(f"\n{failures} pinned model(s) unusable. Fix configs/base.yaml before running arms.")
        return 1
    print("\nAll pinned models reachable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
