"""Pydantic contracts — the structured I/O of the agent.

Two surfaces share these models:
  * the OpenAI-compatible chat API (`/v1/chat/completions`) for drop-in clients;
  * a structured `/v1/agent/run` that returns the answer **with citations and the
    tool trace as data**, not prose — so callers (and the eval harness) can score it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "research-agent"
    messages: list[Message]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None

    @field_validator("messages")
    @classmethod
    def _non_empty(cls, v: list[Message]) -> list[Message]:
        if not v:
            raise ValueError("messages must not be empty")
        if not any(m.role == "user" for m in v):
            raise ValueError("at least one user message is required")
        return v


class Citation(BaseModel):
    """One numbered source referenced by the answer (the [N] markers)."""

    index: int = Field(..., description="The [N] marker this source backs")
    source: str = Field(..., description="Document title / URL")
    origin: str = Field("", description="Tool that produced it: rag_search | web_search")


class ToolCall(BaseModel):
    """One tool invocation captured from the ReAct loop (the agent's reasoning trace)."""

    tool: str
    query: str = ""
    ok: bool = True


class AgentResult(BaseModel):
    """The structured answer returned by `/v1/agent/run`."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    iterations: int = 0
    model: str = ""


class StreamEvent(BaseModel):
    """A step event streamed over SSE as the agent works (tool → observation → token)."""

    type: str  # "tool_call" | "tool_result" | "token" | "final" | "error"
    data: dict = Field(default_factory=dict)
