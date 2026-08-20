"""The self-improvement loop: trust gate, quarantine, promotion, verifier."""

from __future__ import annotations

import asyncio

from codebot.memory.system import MemorySystem
from codebot.metrics import RunRecord

from .conftest import FakeLLM, temp_settings, verdict

TASK = "solve the leetcode daily challenge"


async def _record(mem, sid):
    r = RunRecord(session_id=sid, task=TASK, task_category=await mem.classify_task(TASK),
                  success=True, summary="done", verification_proof="saw Accepted",
                  turns=5, tool_calls=8, errors_encountered=0)
    r.domains_visited = ["leetcode.com"]
    r.trajectory = ["Action: browser_goto", "  -> OK", "Action: browser_paste", "  -> OK"]
    return r


def test_full_loop():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        worked = ["Use browser_paste for code, not browser_type"]

        # cold start
        assert await mem.recall(TASK, depth=0) == ""

        # run A: verified success -> lessons written but quarantined (candidate)
        await mem.on_run_finished(await _record(mem, "A"), verdict(9, True, worked=worked),
                                  verify_text="... Accepted ...", current_url="https://leetcode.com/x")
        assert await mem.recall(TASK, depth=0) == ""

        # hallucinated success: live page lacks the signal -> not verified, no poison
        await mem.on_run_finished(await _record(mem, "H"), verdict(9, True, worked=["fabricated tip"]),
                                  verify_text="Wrong Answer", current_url="https://leetcode.com/x")
        assert mem.store.conn.execute(
            "SELECT verified FROM runs WHERE run_id='H'").fetchone()["verified"] == 0

        # run B: second verified success -> promote to active -> recalled
        await mem.on_run_finished(await _record(mem, "B"), verdict(9, True, worked=worked),
                                  verify_text="Accepted", current_url="https://leetcode.com/x")
        block = await mem.recall(TASK, depth=0)
        assert "browser_paste" in block
        # the fabricated tip from the hallucinated run must never surface
        assert "fabricated" not in block
        await mem.close()

    asyncio.run(run())


def test_subagent_recall_is_empty():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        assert await mem.recall(TASK, depth=1) == ""  # subagents get no recall block
        await mem.close()

    asyncio.run(run())


def test_durable_selector_filter():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.record_action("leetcode.com", "browser_click", "#submit", True)
        await mem.record_action("leetcode.com", "browser_click", "[data-agent-id='xyz']", True)
        sels = [s["selector"] for s in mem.store.best_selectors("leetcode.com")]
        assert "#submit" in sels
        assert not any("data-agent-id" in s for s in sels)
        await mem.close()

    asyncio.run(run())
