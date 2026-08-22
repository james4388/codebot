"""Skill versioning + offline consolidation: candidate versions, A/B promotion, rollback."""

from __future__ import annotations

import asyncio

from codebot.memory.system import MemorySystem
from codebot.metrics import RunRecord

from .conftest import FakeLLM, temp_settings, verdict, write_skill

TASK = "solve the leetcode daily challenge"
INTENT = "leetcode-daily"
AUTO = "leetcode-daily-auto"


class CountingLLM(FakeLLM):
    """Distinct distilled body per call, so each induced version has its own checksum."""

    def __init__(self):
        self.n = 0

    async def complete(self, messages, temperature=0.2, max_tokens=1024):
        self.n += 1
        return f"### 1. Do step {self.n}\n- browser_click .btn{self.n}\n### 2. Verify\n- read Accepted"


def _verified_run(sid, cost_calls, *, skill=("", 0)):
    r = RunRecord(session_id=sid, task=TASK, task_category=INTENT, success=True,
                  summary="done", turns=3, tool_calls=cost_calls, errors_encountered=0)
    r.domains_visited = ["leetcode.com"]
    r.trajectory = ["Action: browser_click", "  -> OK"]
    r.skill_slug, r.skill_version = skill
    return r


async def _finish(mem, rec):
    await mem.on_run_finished(rec, verdict(9, True), verify_text="Accepted",
                              current_url="https://leetcode.com/x")


def test_induction_bootstraps_v1_and_tags_human_vs_auto():
    async def run():
        cfg = temp_settings()
        # a human-authored skill for the same intent must never be overwritten
        human_dir = cfg.skills_dir / "leetcode-daily"
        human_dir.mkdir(parents=True)
        human_md = human_dir / "SKILL.md"
        human_md.write_text("---\nname: leetcode-daily\ndomain: leetcode.com\nsuccess_signal: accepted\n"
                            "description: >-\n  Human path.\n---\n# Human\n## Steps\n1. x\n")
        before = human_md.read_text()

        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=CountingLLM())
        await mem.startup()
        await _finish(mem, _verified_run("V1", 20))

        versions = mem.store.skill_versions_for(AUTO)
        assert [v["version"] for v in versions] == [1]
        assert mem.store.active_skill_version(AUTO) == 1          # v1 becomes the loadable body
        assert (cfg.skills_dir / AUTO / "versions" / "v1.md").exists()
        assert human_md.read_text() == before                    # human skill untouched

        listing = await mem.skills_context(TASK)
        assert "[human]" in listing                              # human tagged
        assert "(auto·v1·candidate)" in listing                  # agent skill tagged distinctly
        await mem.close()

    asyncio.run(run())


def test_consolidate_promotes_cheaper_version():
    async def run():
        cfg = temp_settings()
        write_skill(cfg, "leetcode-site", domain="leetcode.com", signal="accepted")
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=CountingLLM())
        await mem.startup()

        # v1 bootstrapped from an EXPENSIVE run
        await _finish(mem, _verified_run("V1", 40))
        assert mem.store.active_skill_version(AUTO) == 1
        # then several CHEAP verified runs accrue (consolidate distills v2 from these)
        for i in range(4):
            await _finish(mem, _verified_run(f"C{i}", 8))

        report = await mem.consolidate(INTENT)
        assert AUTO in str(report)

        assert mem.store.active_skill_version(AUTO) == 2          # cheaper v2 wins the A/B
        idx = mem.store.get_skill_index(AUTO)
        assert idx["version"] == 2 and idx["status"] == "active"  # skill proven -> active
        assert "Do step 2" in (cfg.skills_dir / AUTO / "SKILL.md").read_text()
        assert mem.store.get_macro("leetcode.com", INTENT)["status"] == "active"  # fast-path lit
        await mem.close()

    asyncio.run(run())


def test_manual_rollback_reverts_active_version():
    async def run():
        cfg = temp_settings()
        write_skill(cfg, "leetcode-site", domain="leetcode.com", signal="accepted")
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=CountingLLM())
        await mem.startup()
        await _finish(mem, _verified_run("V1", 40))
        for i in range(4):
            await _finish(mem, _verified_run(f"C{i}", 8))
        await mem.consolidate(INTENT)
        assert mem.store.active_skill_version(AUTO) == 2

        res = await mem.rollback(AUTO, 1)
        assert res["active"] == 1
        assert mem.store.active_skill_version(AUTO) == 1
        assert "Do step 1" in (cfg.skills_dir / AUTO / "SKILL.md").read_text()
        await mem.close()

    asyncio.run(run())


def test_condense_trace_map_step_bounds_context():
    async def run():
        cfg = temp_settings()
        cfg.consolidate_trace_budget = 40
        cfg.consolidate_max_map_calls = 3
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=CountingLLM())
        mem._map_calls_left = cfg.consolidate_max_map_calls

        short = "Action: x"
        assert await mem._condense_trace(short) == short              # under budget -> untouched

        long = "Action: click\n  -> OK\n" * 30                        # ~660 chars, over budget
        out = await mem._condense_trace(long)
        assert 0 < len(out) < len(long)                              # compressed by one map call
        assert mem._map_calls_left == cfg.consolidate_max_map_calls - 1

        mem._map_calls_left = 0                                       # cap hit -> no-LLM fallback
        fb = await mem._condense_trace(long)
        assert "middle elided" in fb                                 # keeps head+tail, no call
        await mem.close()

    asyncio.run(run())


def test_consolidate_no_op_without_runs():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=CountingLLM())
        await mem.startup()
        report = await mem.consolidate(INTENT)   # nothing recorded yet -> safe no-op
        assert "error" not in report
        await mem.close()

    asyncio.run(run())
