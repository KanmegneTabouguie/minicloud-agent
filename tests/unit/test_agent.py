"""L1 — the ReAct agent with a FAKE LangGraph agent (no network, no model).

Proves the graph wiring: structured result extraction, citation mapping from tool
output back to the [N] markers, input guardrails, and step streaming.
"""

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app import agent


def _final_messages():
    return [
        AIMessage(content="", tool_calls=[{"name": "rag_search", "args": {"query": "scr"}}]),
        ToolMessage(content="[1] Source: Solvency II art. 101\nThe SCR is the 99.5% VaR.", name="rag_search"),
        AIMessage(content="The SCR is the 99.5% one-year VaR of own funds [1]."),
    ]


class FakeAgent:
    async def ainvoke(self, _inp, config=None):
        return {"messages": _final_messages()}

    async def astream(self, _inp, config=None, stream_mode=None):
        call = AIMessage(content="", tool_calls=[{"name": "rag_search", "args": {"query": "scr"}}])
        obs = ToolMessage(content="[1] Source: Solvency II art. 101", name="rag_search")
        yield {"agent": {"messages": [call]}}
        yield {"tools": {"messages": [obs]}}
        yield {"agent": {"messages": [AIMessage(content="The SCR is defined in [1].")]}}


@pytest.mark.asyncio
async def test_arun_returns_structured_result_with_citations():
    with patch("app.agent._build_agent", return_value=FakeAgent()):
        res = await agent.arun([{"role": "user", "content": "what is the SCR?"}])
    assert "SCR" in res.answer
    assert res.tool_calls and res.tool_calls[0].tool == "rag_search"
    assert any(c.index == 1 for c in res.citations)
    assert res.citations[0].origin == "rag_search"
    assert res.model == agent.DEFAULT_MODEL


@pytest.mark.asyncio
async def test_arun_rejects_oversized_input():
    big = "x" * (agent.settings.max_input_chars + 1)
    with patch("app.agent._build_agent", return_value=FakeAgent()):
        with pytest.raises(ValueError, match="too long"):
            await agent.arun([{"role": "user", "content": big}])


@pytest.mark.asyncio
async def test_arun_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        await agent.arun([{"role": "user", "content": ""}])


@pytest.mark.asyncio
async def test_astream_events_emits_steps_then_final():
    events = []
    with patch("app.agent._build_agent", return_value=FakeAgent()):
        async for ev in agent.astream_events([{"role": "user", "content": "q"}]):
            events.append(ev)
    kinds = [e.type for e in events]
    assert "tool_call" in kinds
    assert "tool_result" in kinds
    assert kinds[-1] == "final"
    assert "[1]" in events[-1].data["answer"]


@pytest.mark.asyncio
async def test_run_wrapper_returns_plain_string():
    with patch("app.agent._build_agent", return_value=FakeAgent()):
        ans = await agent.run([{"role": "user", "content": "q"}])
    assert isinstance(ans, str) and "SCR" in ans
