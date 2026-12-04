"""LangGraph ReAct agent — structured results + step streaming.

All model calls route through the OpenAI-compatible gateway (`config.settings`),
so Presidio/guardrails, Langfuse tracing, rate limiting and cost tracking apply to
every tool-calling step when run on the platform; standalone it hits any OpenAI API.

Two entry points:
  * `arun()`     → an `AgentResult` (answer + citations + tool trace), run to completion;
  * `astream_events()` → an async generator of `StreamEvent`s (tool_call / tool_result /
    final) so the API can stream the agent's reasoning, not just the final text.
"""

from __future__ import annotations

import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from .config import settings
from .observability import callbacks
from .schemas import AgentResult, Citation, StreamEvent, ToolCall
from .tools import TOOLS

logger = logging.getLogger(__name__)

DEFAULT_MODEL = settings.default_model

SYSTEM_PROMPT = (
    "You are a research assistant with access to two tools: "
    "rag_search (internal knowledge base) and web_search (public web via DuckDuckGo). "
    "Always search the internal knowledge base first for proprietary or domain-specific "
    "information. Use web_search only when the knowledge base returns no useful results "
    "or when the user explicitly asks about current events. "
    "Cite your sources in the final answer using the [N] references from tool outputs."
)

_CITE_RE = re.compile(r"\[(\d+)\]")
_SOURCE_RE = re.compile(r"\[(\d+)\]\s*(?:Source:\s*)?(.+)")


def _build_agent(model_name: str):
    """Build a fresh ReAct agent. Patched in tests to avoid any network."""
    llm = ChatOpenAI(model=model_name, base_url=settings.llm_v1_url, api_key=settings.llm_api_key)
    return create_react_agent(llm, TOOLS)


def _validate(messages: list[dict]) -> None:
    """Input guardrail: reject empty / oversized conversations before spending tokens."""
    total = sum(len(m.get("content", "") or "") for m in messages)
    if total == 0:
        raise ValueError("empty input")
    if total > settings.max_input_chars:
        raise ValueError(f"input too long ({total} > {settings.max_input_chars} chars)")


def _to_lc(messages: list[dict]):
    lc = [SystemMessage(content=SYSTEM_PROMPT)]
    for m in messages:
        role, content = m.get("role", ""), m.get("content", "")
        if role == "user":
            lc.append(HumanMessage(content=content))
        elif role == "assistant":
            lc.append(AIMessage(content=content))
    return lc


def _citations_from(tool_messages: list[tuple[str, str]], answer: str) -> list[Citation]:
    """Map the [N] markers the answer actually uses back to tool-output sources."""
    referenced = {int(n) for n in _CITE_RE.findall(answer)}
    seen: dict[int, Citation] = {}
    for origin, text in tool_messages:
        for line in text.splitlines():
            m = _SOURCE_RE.match(line.strip())
            if not m:
                continue
            idx = int(m.group(1))
            if referenced and idx not in referenced:
                continue
            seen.setdefault(idx, Citation(index=idx, source=m.group(2).strip()[:200], origin=origin))
    return [seen[k] for k in sorted(seen)]


def _summarise(result: dict, model_name: str) -> AgentResult:
    msgs = result.get("messages", [])
    answer = "Agent completed without producing a final answer."
    for msg in reversed(msgs):
        if isinstance(msg, AIMessage) and msg.content:
            answer = str(msg.content)
            break

    tool_calls: list[ToolCall] = []
    tool_outputs: list[tuple[str, str]] = []
    for msg in msgs:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", []) or []:
                tool_calls.append(ToolCall(tool=tc.get("name", "?"), query=str(tc.get("args", {}).get("query", ""))))
        elif isinstance(msg, ToolMessage):
            tool_outputs.append((getattr(msg, "name", "") or "", str(msg.content)))

    return AgentResult(
        answer=answer,
        citations=_citations_from(tool_outputs, answer),
        tool_calls=tool_calls,
        iterations=len(tool_calls),
        model=model_name,
    )


async def arun(messages: list[dict], model_name: str = DEFAULT_MODEL) -> AgentResult:
    """Run the agent to completion and return a structured result."""
    _validate(messages)
    agent = _build_agent(model_name)
    config = {"recursion_limit": settings.max_iterations * 2 + 1, "callbacks": callbacks()}
    result = await agent.ainvoke({"messages": _to_lc(messages)}, config=config)
    return _summarise(result, model_name)


async def astream_events(messages: list[dict], model_name: str = DEFAULT_MODEL):
    """Yield `StreamEvent`s as the agent works: each tool call, its result, then the final answer."""
    _validate(messages)
    agent = _build_agent(model_name)
    config = {"recursion_limit": settings.max_iterations * 2 + 1, "callbacks": callbacks()}
    final_answer = ""
    async for update in agent.astream({"messages": _to_lc(messages)}, config=config, stream_mode="updates"):
        for _node, payload in update.items():
            for msg in payload.get("messages", []):
                if isinstance(msg, AIMessage):
                    for tc in getattr(msg, "tool_calls", []) or []:
                        yield StreamEvent(type="tool_call", data={"tool": tc.get("name"), "args": tc.get("args", {})})
                    if msg.content:
                        final_answer = str(msg.content)
                elif isinstance(msg, ToolMessage):
                    preview = str(msg.content)[:200]
                    yield StreamEvent(type="tool_result", data={"tool": getattr(msg, "name", ""), "preview": preview})
    yield StreamEvent(type="final", data={"answer": final_answer})


# Backwards-compatible thin wrapper (old callers expected a plain string).
async def run(messages: list[dict], model_name: str = DEFAULT_MODEL) -> str:
    return (await arun(messages, model_name)).answer
