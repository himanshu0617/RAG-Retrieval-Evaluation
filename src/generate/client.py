"""Gemini client with retry, concurrency caps and token accounting.

Shared by question drafting (M4), answer generation (M8) and judging (M8).

A full ladder run makes roughly 700 API calls. Hitting the free-tier
per-minute limit midway does not raise a loud error -- it produces a partial
result set that looks exactly like a complete one. So every call goes through
retry-with-backoff here, and callers get usage counted back so cost and token
figures come from the API rather than an estimate.
"""

from __future__ import annotations

import collections
import os
import random
import re
import time
from dataclasses import dataclass, field

from src.config import GeminiConfig
from src.logging_setup import get_logger

log = get_logger(__name__)

# Errors worth retrying: rate limits, transient server faults, timeouts.
_RETRYABLE_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "resource_exhausted",
    "unavailable",
    "deadline",
    "timeout",
)


# The server tells us exactly how long to wait. Honouring it beats guessing:
# a blind exponential backoff either sleeps too long or retries too early, and
# an early retry still consumes quota.
_RETRY_DELAY = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)

# Past this, a 429 is a quota that will not recover inside this run (a daily
# cap), and grinding through retries burns what is left of it.
_MAX_HONOURED_DELAY_S = 60.0


class GeminiUnavailableError(RuntimeError):
    """A pinned model could not be reached or does not exist."""


class GeminiQuotaExhaustedError(GeminiUnavailableError):
    """A quota that will not recover within this run.

    Raised rather than retried. gemini-3.5-flash allows 20 requests per DAY on
    the free tier; retrying that is not patience, it is throwing away the
    remaining quota on requests that cannot succeed.
    """


def _server_retry_delay(exc: Exception) -> float | None:
    match = _RETRY_DELAY.search(str(exc))
    return float(match.group(1)) if match else None


@dataclass
class Usage:
    """Token accounting, summed across calls."""

    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    retries: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def add(self, prompt: int, output: int, thinking: int, ms: float) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.output_tokens += output
        self.thinking_tokens += thinking
        self.latencies_ms.append(ms)

    def as_dict(self) -> dict[str, int | float]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            # Gemini 3.x charges thinking tokens. Reporting output alone would
            # understate the real cost of every generated answer.
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.prompt_tokens + self.output_tokens + self.thinking_tokens,
            "retries": self.retries,
        }


def _is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE_MARKERS)


class GeminiClient:
    """Thin wrapper over google-genai, pinned to one config."""

    def __init__(self, config: GeminiConfig, api_key: str | None = None) -> None:
        self.config = config
        self.usage = Usage()
        key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise GeminiUnavailableError(
                "GEMINI_API_KEY is not set. Retrieval runs fully offline, but "
                "generation and judging need a key. Add it to .env:\n"
                "    GEMINI_API_KEY=your-key-here"
            )
        from google import genai
        from google.genai import types as _types

        self._genai = genai
        # An explicit timeout is load-bearing. The SDK default waits forever,
        # and a hung request looks identical to a slow one: no error, no
        # progress, nothing in the log. Milliseconds, per the SDK.
        self._client = genai.Client(
            api_key=key,
            http_options=_types.HttpOptions(timeout=int(config.timeout_s * 1000)),
        )
        self._call_times: collections.deque[float] = collections.deque()

    def _respect_rate_limit(self) -> None:
        """Block until a request fits inside the configured per-minute budget.

        Proactive, because a 429 still counts against the quota it reports. The
        cheapest rate limit is the one you never trip.
        """
        limit = self.config.requests_per_minute
        while len(self._call_times) >= limit:
            oldest = self._call_times[0]
            wait = 60.0 - (time.monotonic() - oldest)
            if wait <= 0:
                self._call_times.popleft()
                continue
            log.info("rate_limit_wait", seconds=round(wait, 1), limit_per_min=limit)
            time.sleep(wait + 0.05)
        self._call_times.append(time.monotonic())
        while self._call_times and time.monotonic() - self._call_times[0] > 60.0:
            self._call_times.popleft()

    def generate(self, prompt: str, system: str | None = None) -> str:
        """One completion, rate-limited and retried on transient failures."""
        from google.genai import types

        cfg = types.GenerateContentConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            system_instruction=system,
        )

        last: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                self._respect_rate_limit()
                started = time.perf_counter()
                response = self._client.models.generate_content(
                    model=self.config.model_id, contents=prompt, config=cfg
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                usage = response.usage_metadata
                self.usage.add(
                    prompt=int(usage.prompt_token_count or 0),
                    output=int(usage.candidates_token_count or 0),
                    thinking=int(getattr(usage, "thoughts_token_count", 0) or 0),
                    ms=elapsed_ms,
                )
                return (response.text or "").strip()

            except Exception as exc:  # noqa: BLE001 -- classified below
                last = exc
                server_delay = _server_retry_delay(exc)
                if server_delay is not None and server_delay > _MAX_HONOURED_DELAY_S:
                    raise GeminiQuotaExhaustedError(
                        f"{self.config.model_id} quota will not recover within this run "
                        f"(server asked for {server_delay:.0f}s). This is a daily cap, "
                        "not a rate limit. Either wait for it to reset, pin a model with "
                        "a per-minute quota, or enable billing.\n"
                        f"Original error: {exc}"
                    ) from exc

                if not _is_retryable(exc) or attempt == self.config.max_retries:
                    break

                # Honour the server's own delay when it gives one. Jitter is
                # added because without it, callers rate-limited together retry
                # in lockstep and trip the limit again at the same moment.
                delay = (
                    server_delay + random.uniform(0, 0.5)
                    if server_delay is not None
                    else min(2.0**attempt, 30.0) + random.uniform(0, 1.0)
                )
                self.usage.retries += 1
                log.warning(
                    "gemini_retry",
                    attempt=attempt + 1,
                    delay_s=round(delay, 2),
                    error=str(exc)[:160],
                )
                time.sleep(delay)

        raise GeminiUnavailableError(
            f"{self.config.model_id} failed after {self.config.max_retries} retries: {last}"
        ) from last
