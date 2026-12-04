"""L1 — the FastAPI layer (agent fully mocked)."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.schemas import AgentResult, StreamEvent


@pytest.fixture()
def client():
    from app.main import app

    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ready(client):
    assert client.get("/ready").json()["status"] == "ready"


def test_list_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "research-agent" in ids


def test_chat_completions_non_stream(client):
    mock = AsyncMock(return_value=AgentResult(answer="mocked answer", model="mistral-small"))
    with patch("app.main.arun", mock):
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "mocked answer"
    mock.assert_awaited_once()


def test_agent_run_structured(client):
    result = AgentResult(answer="a [1]", citations=[{"index": 1, "source": "S2 art.101", "origin": "rag_search"}])
    with patch("app.main.arun", AsyncMock(return_value=result)):
        r = client.post("/v1/agent/run", json={"messages": [{"role": "user", "content": "q"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "a [1]"
    assert body["citations"][0]["index"] == 1


def test_chat_completions_stream(client):
    async def _fake(messages, model_name=None):
        yield StreamEvent(type="tool_call", data={"tool": "rag_search", "args": {"query": "q"}})
        yield StreamEvent(type="final", data={"answer": "final answer"})

    with patch("app.main.astream_events", _fake):
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.status_code == 200
    assert "[DONE]" in r.text
    assert "final answer" in r.text


def test_empty_messages_rejected_422(client):
    r = client.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == 422
