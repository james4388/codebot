"""The append-only notebook (take_note / review_notes) — memory outside the context window."""

from __future__ import annotations

import asyncio

from codebot.agent.tools import CodebotToolsRegistry
from codebot.memory.system import MemorySystem
from codebot.session import AgentState, RunContext

from .conftest import FakeLLM, temp_settings


class DummyBrowser:
    page = None
    current_domain = ""
    new_tab_opened = False


def _registry(cfg):
    mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())
    ctx = RunContext(config=cfg, log=lambda *a, **k: None, browser=DummyBrowser(),
                     memory=mem, session_id="notetest", llm=FakeLLM())
    return CodebotToolsRegistry(ctx, AgentState(), 0), ctx, mem


def test_notebook_accumulates_and_persists():
    async def run():
        cfg = temp_settings()
        reg, ctx, mem = _registry(cfg)

        assert "empty" in (await reg.review_notes()).output

        r1 = await reg.take_note("Code of Conduct requires reporting conflicts of interest.")
        assert "1 notes" in r1.output
        await reg.take_note("Anti-bribery policy: never accept gifts over $50.")

        review = await reg.review_notes()
        assert "conflicts of interest" in review.output
        assert "Anti-bribery" in review.output
        assert "2 notes" in review.output

        # persisted to disk (survives even if the process dies mid-run)
        notes_file = cfg.logs_dir / "notes_notetest.md"
        assert notes_file.exists()
        disk = notes_file.read_text()
        assert "conflicts of interest" in disk and "Anti-bribery" in disk

        # notebook is separate from the injected scratchpad
        await reg.update_memory("on slide 4 of 9")
        assert reg.state.scratchpad == "on slide 4 of 9"
        assert len(reg.state.notes) == 2

        await mem.close()

    asyncio.run(run())


def test_review_notes_paginates_when_huge():
    async def run():
        cfg = temp_settings()
        reg, ctx, mem = _registry(cfg)
        for i in range(200):
            await reg.take_note(f"Note {i}: " + "detail " * 15)

        p1 = (await reg.review_notes(1)).output
        assert "page 1/" in p1
        assert "review_notes(page=2)" in p1          # footer nudges to the next page
        assert len(p1) <= cfg.max_tool_result_chars   # each page fits under truncation

        p2 = (await reg.review_notes(2)).output
        assert "page 2/" in p2
        assert p2.split("\n", 1)[1] != p1.split("\n", 1)[1]  # different content

        # a small notebook returns everything with no page markers
        reg2, _, mem2 = _registry(cfg)
        await reg2.take_note("only one")
        small = (await reg2.review_notes()).output
        assert "page" not in small and "only one" in small
        await mem.close()
        await mem2.close()

    asyncio.run(run())
