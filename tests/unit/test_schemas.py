"""L1 — the Pydantic I/O contract (input guardrails live here)."""

import pytest
from pydantic import ValidationError

from app.schemas import AgentResult, ChatRequest, Citation


def test_chat_request_requires_a_user_message():
    with pytest.raises(ValidationError):
        ChatRequest(messages=[{"role": "assistant", "content": "hi"}])


def test_chat_request_rejects_empty_messages():
    with pytest.raises(ValidationError):
        ChatRequest(messages=[])


def test_chat_request_accepts_valid():
    req = ChatRequest(messages=[{"role": "user", "content": "q"}])
    assert req.model == "research-agent"
    assert req.stream is False


def test_agent_result_defaults():
    r = AgentResult(answer="a")
    assert r.citations == []
    assert r.tool_calls == []
    assert r.iterations == 0


def test_citation_shape():
    c = Citation(index=1, source="Solvency II art. 101", origin="rag_search")
    assert c.index == 1 and c.origin == "rag_search"
