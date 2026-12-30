"""Request tracing: a correlation id and per-stage spans (spec M9).

Small on purpose. The service already times every stage and already logs
structured JSON; what was missing is the thread that ties one request's log
lines together. Without a correlation id, two concurrent slow requests
interleave into a log that shows six stages and no way to tell which belongs
to which.

The id lives in a ContextVar rather than being passed down the call stack, so
retrieval and generation do not need a tracing parameter threaded through
them just to be observable.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from src.logging_setup import get_logger

log = get_logger(__name__)

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:12]
    _request_id.set(rid)
    return rid


def current_request_id() -> str | None:
    return _request_id.get()


@contextmanager
def span(stage: str, **fields):
    """Time one stage and emit it with the request id attached.

    Emits on failure too, with the exception type. A stage that raised is the
    one you most want the timing for, and a tracer that only logs success
    hides exactly the requests worth investigating.
    """
    started = time.perf_counter()
    try:
        yield
    except Exception as exc:
        log.warning(
            "stage_failed",
            stage=stage,
            request_id=current_request_id(),
            ms=round((time.perf_counter() - started) * 1000.0, 2),
            error=type(exc).__name__,
            **fields,
        )
        raise
    else:
        log.info(
            "stage_complete",
            stage=stage,
            request_id=current_request_id(),
            ms=round((time.perf_counter() - started) * 1000.0, 2),
            **fields,
        )
