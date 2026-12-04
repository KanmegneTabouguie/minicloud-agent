"""Resilient tools for the research agent.

Both tools are defensive by design: bounded timeouts, retry-with-backoff, and —
for the networked RAG backend — a circuit breaker so a dead dependency fails fast
instead of stalling every request. A tool never raises into the agent loop; on
failure it returns a short, model-readable "unavailable" string so the ReAct agent
can decide to fall back to the other tool.
"""

from __future__ import annotations

import logging

import httpx
from langchain_core.tools import tool

from .config import settings
from .resilience import CircuitBreaker, with_retry

logger = logging.getLogger(__name__)

_rag_breaker = CircuitBreaker("rag_search", fail_max=3, reset_after=30.0)


@tool
async def rag_search(query: str, collection: str = "") -> str:
    """Search the internal knowledge base for relevant documents and context.
    Use this FIRST for questions about company policies, regulations, stored
    documents, insurance products, or anything in the organisation's repository."""

    async def _call() -> list[dict]:
        payload: dict = {"query": query, "top_k": 5}
        if collection:
            payload["collection"] = collection
        async with httpx.AsyncClient(timeout=settings.tool_timeout_s) as client:
            resp = await client.post(f"{settings.rag_ingest_url}/query", json=payload)
            resp.raise_for_status()
        return resp.json().get("results", [])

    try:
        chunks = await with_retry(_call, retries=settings.tool_retries, breaker=_rag_breaker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("rag_search unavailable: %s", exc)
        return f"Knowledge base search unavailable ({type(exc).__name__}); try web_search."

    if not chunks:
        return "No relevant documents found in the knowledge base for this query."
    parts = []
    for i, chunk in enumerate(chunks[:5], 1):
        source = chunk.get("source", "Unknown")
        text = (chunk.get("text") or chunk.get("content") or "")[:600]
        parts.append(f"[{i}] Source: {source}\n{text}")
    return "\n\n".join(parts)


@tool
async def web_search(query: str) -> str:
    """Search the public web via DuckDuckGo for current information, news, or facts
    not in the internal knowledge base. Use for recent events, external regulatory
    updates, market data, or general-knowledge questions."""

    async def _call() -> list[dict]:
        from ddgs import DDGS

        # ddgs is sync; it's fast and bounded by max_results, acceptable in a tool.
        return list(DDGS().text(query, max_results=5))

    try:
        results = await with_retry(_call, retries=1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("web_search unavailable: %s", exc)
        return f"Web search unavailable ({type(exc).__name__})."

    if not results:
        return "No web results found for this query."
    parts = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        url = r.get("href", "")
        snippet = (r.get("body") or "")[:400]
        parts.append(f"[{i}] {title}\n{url}\n{snippet}")
    return "\n\n".join(parts)


TOOLS = [rag_search, web_search]
