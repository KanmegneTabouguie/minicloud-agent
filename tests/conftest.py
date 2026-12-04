"""Stub the heavy AI deps so the unit/contract suite runs with NO cluster and NO
langchain/langgraph install — only fastapi + httpx + pytest are needed.

The message classes are *real* lightweight classes (not MagicMocks) so the agent's
`isinstance(msg, AIMessage)` dispatch works exactly as in production.
"""

import sys
import types
from unittest.mock import MagicMock


# --- langchain_core.messages: real classes so isinstance() dispatch is faithful ---
class _Base:
    def __init__(self, content="", **kw):
        self.content = content
        for k, v in kw.items():
            setattr(self, k, v)


class AIMessage(_Base):
    def __init__(self, content="", tool_calls=None, **kw):
        super().__init__(content, **kw)
        self.tool_calls = tool_calls or []


class HumanMessage(_Base):
    pass


class SystemMessage(_Base):
    pass


class ToolMessage(_Base):
    def __init__(self, content="", name="", **kw):
        super().__init__(content, **kw)
        self.name = name


_msgs = types.ModuleType("langchain_core.messages")
for _c in (AIMessage, HumanMessage, SystemMessage, ToolMessage):
    setattr(_msgs, _c.__name__, _c)

_tools = types.ModuleType("langchain_core.tools")
_tools.tool = lambda f: f  # pass-through: tools stay plain async functions in tests

sys.modules.setdefault("langchain_core", types.ModuleType("langchain_core"))
sys.modules["langchain_core.messages"] = _msgs
sys.modules["langchain_core.tools"] = _tools

_lo = types.ModuleType("langchain_openai")
_lo.ChatOpenAI = MagicMock(name="ChatOpenAI")
sys.modules["langchain_openai"] = _lo

_lg = types.ModuleType("langgraph")
_lgp = types.ModuleType("langgraph.prebuilt")
_lgp.create_react_agent = MagicMock(name="create_react_agent")
sys.modules["langgraph"] = _lg
sys.modules["langgraph.prebuilt"] = _lgp

_ddgs = types.ModuleType("ddgs")
_ddgs.DDGS = MagicMock(name="DDGS")
sys.modules["ddgs"] = _ddgs
