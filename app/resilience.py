"""Small, dependency-free resilience primitives for tool calls.

An external tool (the RAG backend) can be slow or down. We wrap it with:
  * a bounded **retry** with exponential backoff, and
  * a **circuit breaker** that, after N consecutive failures, "opens" for a
    cooldown and fails fast — so a dead dependency doesn't make every request
    hang for `timeout × retries`. The agent then just proceeds without that tool.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """Trips open after `fail_max` consecutive failures; resets after `reset_after` s."""

    def __init__(self, name: str, fail_max: int = 3, reset_after: float = 30.0) -> None:
        self.name = name
        self.fail_max = fail_max
        self.reset_after = reset_after
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.reset_after:
            # half-open: allow one trial through
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.fail_max:
            self._opened_at = time.monotonic()
            logger.warning("circuit '%s' OPEN after %d failures", self.name, self._failures)


async def with_retry[T](
    fn: Callable[[], Awaitable[T]],
    *,
    retries: int = 2,
    base_delay: float = 0.25,
    breaker: CircuitBreaker | None = None,
) -> T:
    """Run `fn` with bounded exponential-backoff retry, honouring a circuit breaker.

    Raises the last exception if all attempts fail (or fast if the breaker is open).
    """
    if breaker is not None and breaker.is_open:
        raise RuntimeError(f"circuit '{breaker.name}' is open")

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = await fn()
            if breaker is not None:
                breaker.record_success()
            return result
        except Exception as exc:  # noqa: BLE001 — deliberately broad: we retry any tool failure
            last_exc = exc
            if breaker is not None:
                breaker.record_failure()
            if attempt < retries:
                await asyncio.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc
