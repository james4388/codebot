"""Build the real ADK agent to catch tool-schema / signature issues offline."""

from __future__ import annotations

import asyncio

from codebot.agent.agent import CodebotAgent
from codebot.memory.system import MemorySystem
from codebot.session import RunContext

from .conftest import FakeLLM, temp_settings


class DummyBrowser:
    page = None
    current_domain = ""
    new_tab_opened = False


def test_build_adk_agent_and_tools():
    async def run():
        cfg = temp_settings()
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        ctx = RunContext(config=cfg, log=lambda *a, **k: None, browser=DummyBrowser(),
                         memory=mem, session_id="t", llm=FakeLLM())
        agent = CodebotAgent(ctx, depth=0)
        adk = await agent.create_adk_agent("do something")
        assert adk.tools, "expected a non-empty tool list"
        # subagent (depth>0) must also build and gets invoke_subagent up to max_depth
        sub = CodebotAgent(ctx, depth=1, role="Solver", persona="expert")
        adk_sub = await sub.create_adk_agent("subtask")
        assert adk_sub.tools
        await mem.close()

    asyncio.run(run())
