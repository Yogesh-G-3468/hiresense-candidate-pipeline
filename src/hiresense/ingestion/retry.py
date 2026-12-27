"""Retry helper with exponential backoff and jitter for transient failures."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger("hiresense.retry")
T = TypeVar("T")


class NonRetryableError(Exception):
    """Error class that should immediately abort retries (e.g. schema/budget failure)."""


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 0.2,
    max_delay_seconds: float = 5.0,
    retryable_exceptions: tuple[type[BaseException], ...] = (
        OSError,
        TimeoutError,
        ConnectionError,
        RuntimeError,
    ),
    operation_name: str = "operation",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute `fn` with bounded exponential backoff and jitter."""
    attempt = 0
    while True:
        try:
            return fn()
        except NonRetryableError:
            raise
        except retryable_exceptions as exc:
            attempt += 1
            if attempt > max_retries:
                logger.error("%s failed after %d retries: %s", operation_name, max_retries, type(exc).__name__)
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            wait = delay + jitter
            logger.warning(
                "%s transient failure (attempt %d/%d, retrying in %.2fs): %s",
                operation_name,
                attempt,
                max_retries,
                wait,
                type(exc).__name__,
            )
            sleep_fn(wait)
