"""Structured logging.

Every run emits JSON lines so that per-stage timings and retrieval decisions
can be parsed back out of logs rather than eyeballed. Human-readable console
output is available for interactive work via ``fmt="console"``.
"""

from __future__ import annotations

import logging
import sys
from typing import Literal

import structlog

_CONFIGURED = False


def configure_logging(
    level: str = "INFO",
    fmt: Literal["json", "console"] = "json",
) -> None:
    """Configure structlog once per process. Repeat calls are no-ops."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    # force=True matters: if anything else already attached a root handler
    # (pytest, uvicorn, a library import), a plain basicConfig call is silently
    # a no-op and our structured output never reaches stdout.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )

    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    processors.append(
        structlog.dev.ConsoleRenderer()
        if fmt == "console"
        else structlog.processors.JSONRenderer(sort_keys=True)
    )

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    configure_logging()
    return structlog.get_logger(name)


def _reset_for_tests() -> None:
    """Drop the once-only guard so a test can reconfigure logging."""
    global _CONFIGURED
    _CONFIGURED = False
    structlog.reset_defaults()
