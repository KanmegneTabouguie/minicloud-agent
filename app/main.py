"""Minicloud Agent Runtime — OpenAI-compatible FastAPI service.

Exposes a LangGraph ReAct agent two ways:
  * `/v1/chat/completions` — a drop-in OpenAI chat model (register as `research-agent`
    in LiteLLM → usable from Open WebUI). With `stream: true` it streams the agent's
    **reasoning steps** (each tool call + result) before the final answer, so the UI
    shows the agent working, not a spinner.
  * `/v1/agent/run` — a structured endpoint returning the answer **with citations and
    the tool trace as JSON**, for programmatic callers and the eval harness.

Architecture:
  Client → (LiteLLM) → minicloud-agent:8080 → LangGraph ReAct agent
                                              ├── rag_search → rag-ingest (resilient)
                                              ├── web_search → DuckDuckGo (resilient)
                                              └── model calls → OpenAI-compatible gateway
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .agent import DEFAULT_MODEL, arun, astream_events
from .config import settings
from .schemas import AgentResult, ChatRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Minicloud Agent Runtime", version="2.0.0", docs_url="/docs")

AGENT_MODEL_IDS = ["research-agent"]
MODEL_TO_LLM = {"research-agent": DEFAULT_MODEL}


@app.get("/health")
async def health():
    return {"status": "ok", "service": "minicloud-agent", "langfuse": settings.langfuse_enabled}


@app.get("/ready")
async def ready():
    return {"status": "ready"}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": 1700000000, "owned_by": "minicloud"}
            for mid in AGENT_MODEL_IDS
        ],
    }


def _chunk(request_id: str, model: str, content: str, finish: str | None = None) -> str:
    data = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": ({} if finish else {"content": content}), "finish_reason": finish}],
    }
    return f"data: {json.dumps(data)}\n\n"


async def _sse(request_id: str, model: str, messages: list[dict], llm_model: str):
    """Stream reasoning steps, then the final answer, as OpenAI-compatible SSE chunks."""
    try:
        async for ev in astream_events(messages, model_name=llm_model):
            if ev.type == "tool_call":
                q = ev.data.get("args", {}).get("query", "")
                yield _chunk(request_id, model, f"🔧 `{ev.data.get('tool')}` → {q}\n")
            elif ev.type == "tool_result":
                yield _chunk(request_id, model, f"📄 {ev.data.get('tool')}: {ev.data.get('preview', '')[:120]}…\n")
            elif ev.type == "final":
                answer = ev.data.get("answer", "")
                yield _chunk(request_id, model, f"\n---\n{answer}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("stream failed")
        yield _chunk(request_id, model, f"\n[error: {exc}]")
    yield _chunk(request_id, model, "", finish="stop")
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    request_id = f"chatcmpl-agent-{uuid.uuid4().hex[:8]}"
    llm_model = MODEL_TO_LLM.get(request.model, DEFAULT_MODEL)
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    logger.info("request id=%s model=%s stream=%s msgs=%d", request_id, request.model, request.stream, len(messages))

    if request.stream:
        return StreamingResponse(
            _sse(request_id, request.model, messages, llm_model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result = await asyncio.wait_for(arun(messages, model_name=llm_model), timeout=settings.request_timeout_s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="agent timed out") from exc

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result.answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/agent/run", response_model=AgentResult)
async def agent_run(request: ChatRequest):
    """Structured run: returns the answer with citations + tool trace as JSON."""
    llm_model = MODEL_TO_LLM.get(request.model, DEFAULT_MODEL)
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    try:
        return await asyncio.wait_for(arun(messages, model_name=llm_model), timeout=settings.request_timeout_s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="agent timed out") from exc
