"""Central configuration — all runtime knobs via env, with safe defaults.

The service is **cluster-independent**: with only an OpenAI-compatible endpoint
(`LITELLM_BASE_URL` / `OPENAI_BASE_URL`) and a key it runs anywhere — laptop,
CI, or the platform. Everything else (RAG backend, Langfuse) degrades gracefully
when its env is absent, so a missing dependency never crashes a request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get(*names: str, default: str = "") -> str:
    """First non-empty value among several env var names (alias support)."""
    for n in names:
        v = os.getenv(n)
        if v:
            return v
    return default


@dataclass(frozen=True)
class Settings:
    # LLM gateway — any OpenAI-compatible endpoint (LiteLLM on the platform, or
    # api.openai.com / a local llama.cpp / Ollama's /v1 when running standalone).
    llm_base_url: str = _get("LITELLM_BASE_URL", "OPENAI_BASE_URL", default="http://litellm.ai.svc.cluster.local:4000")
    llm_api_key: str = _get("LITELLM_API_KEY", "OPENAI_API_KEY", default="sk-agent-internal")
    default_model: str = _get("AGENT_DEFAULT_MODEL", default="mistral-small")

    # Agent guardrails.
    max_iterations: int = int(_get("AGENT_MAX_ITERATIONS", default="6"))
    max_input_chars: int = int(_get("AGENT_MAX_INPUT_CHARS", default="8000"))
    request_timeout_s: float = float(_get("AGENT_REQUEST_TIMEOUT_S", default="90"))

    # RAG backend (optional — tool degrades to "unavailable" when unreachable).
    rag_ingest_url: str = _get("RAG_INGEST_URL", default="http://rag-ingest.ai.svc.cluster.local:8001")
    tool_timeout_s: float = float(_get("AGENT_TOOL_TIMEOUT_S", default="10"))
    tool_retries: int = int(_get("AGENT_TOOL_RETRIES", default="2"))

    @property
    def llm_v1_url(self) -> str:
        base = self.llm_base_url.rstrip("/")
        return base if base.endswith("/v1") else f"{base}/v1"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


settings = Settings()
