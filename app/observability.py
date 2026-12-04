"""Optional Langfuse tracing — wired, but a no-op when unconfigured.

If `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are set, every LLM + tool step is
traced via the LangChain callback handler. Without them (laptop, CI), `handler()`
returns `None` and the agent runs untraced — same code path, zero hard dependency.
"""

from __future__ import annotations

import logging

from .config import settings

logger = logging.getLogger(__name__)

_handler = None
_initialised = False


def handler():
    """Return a cached Langfuse CallbackHandler, or None if tracing is off/unavailable."""
    global _handler, _initialised
    if _initialised:
        return _handler
    _initialised = True
    if not settings.langfuse_enabled:
        logger.info("Langfuse disabled (no keys) — running untraced")
        return None
    try:
        from langfuse.callback import CallbackHandler

        _handler = CallbackHandler()
        logger.info("Langfuse tracing enabled")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse keys set but handler init failed (%s) — untraced", exc)
        _handler = None
    return _handler


def callbacks() -> list:
    h = handler()
    return [h] if h is not None else []
