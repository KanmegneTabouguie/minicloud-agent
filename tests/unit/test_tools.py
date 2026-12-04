"""L1 — tool resilience: timeouts/failures degrade to a model-readable string,
and the circuit breaker opens after repeated failures (fail-fast)."""

from unittest.mock import patch

import pytest

from app import tools
from app.resilience import CircuitBreaker, with_retry


@pytest.mark.asyncio
async def test_rag_search_degrades_on_backend_failure():
    # httpx client raises → tool must NOT raise; returns an "unavailable" hint.
    with patch("app.tools.httpx.AsyncClient", side_effect=RuntimeError("conn refused")):
        out = await tools.rag_search("premium reserves")
    assert "unavailable" in out.lower()


@pytest.mark.asyncio
async def test_web_search_degrades_when_ddgs_fails():
    with patch("app.tools.settings"):
        # DDGS is a MagicMock from conftest; make .text raise
        import ddgs

        ddgs.DDGS.return_value.text.side_effect = RuntimeError("boom")
        out = await tools.web_search("latest ACPR guidance")
    assert "unavailable" in out.lower()


@pytest.mark.asyncio
async def test_circuit_breaker_opens_then_fast_fails():
    cb = CircuitBreaker("t", fail_max=2, reset_after=999)

    async def always_fail():
        raise ValueError("nope")

    # two failures trip it
    for _ in range(2):
        with pytest.raises(ValueError):
            await with_retry(always_fail, retries=0, breaker=cb)
    assert cb.is_open
    # now it fast-fails without calling fn
    with pytest.raises(RuntimeError, match="open"):
        await with_retry(always_fail, retries=0, breaker=cb)


@pytest.mark.asyncio
async def test_with_retry_succeeds_after_transient_failure():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise ValueError("transient")
        return "ok"

    assert await with_retry(flaky, retries=2, base_delay=0) == "ok"
    assert calls["n"] == 2
