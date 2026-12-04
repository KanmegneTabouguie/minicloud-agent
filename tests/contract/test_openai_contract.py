"""L3 — contract: responses match the OpenAI chat shape that Open WebUI / LiteLLM expect.

A consumer (Open WebUI) only works if the JSON keys are exactly right, so we pin them.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.schemas import AgentResult, StreamEvent


@pytest.fixture()
def client():
    from app.main import app

    return TestClient(app)


def test_models_list_shape(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    m = body["data"][0]
    assert {"id", "object", "created", "owned_by"} <= set(m)
    assert m["object"] == "model"


def test_chat_completion_object_shape(client):
    with patch("app.main.arun", AsyncMock(return_value=AgentResult(answer="hi"))):
        body = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]}).json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    assert {"prompt_tokens", "completion_tokens", "total_tokens"} <= set(body["usage"])


def test_stream_chunk_shape(client):
    async def _fake(messages, model_name=None):
        yield StreamEvent(type="final", data={"answer": "x"})

    with patch("app.main.astream_events", _fake):
        text = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "q"}], "stream": True},
        ).text
    # every SSE data line (except [DONE]) is a chat.completion.chunk with a choices[0].delta
    import json

    for line in text.splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            chunk = json.loads(line[len("data:"):].strip())
            assert chunk["object"] == "chat.completion.chunk"
            assert "delta" in chunk["choices"][0]
