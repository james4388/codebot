"""The self-improvement loop: trust gate, quarantine, promotion, verifier."""

from __future__ import annotations

import asyncio

from codebot.memory.system import MemorySystem
from codebot.metrics import RunRecord

from .conftest import FakeLLM, temp_settings, verdict, write_skill

TASK = "solve the leetcode daily challenge"


def _mem(cfg=None):
    """A memory system whose leetcode runs can be verified (signal declared in a skill)."""
    cfg = cfg or temp_settings()
    write_skill(cfg, "leetcode-site", domain="leetcode.com", signal="accepted")
    return MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())


async def _record(mem, sid):
    r = RunRecord(session_id=sid, task=TASK, task_category=await mem.classify_task(TASK),
                  success=True, summary="done", verification_proof="saw Accepted",
                  turns=5, tool_calls=8, errors_encountered=0)
    r.domains_visited = ["leetcode.com"]
    r.trajectory = ["Action: browser_goto", "  -> OK", "Action: browser_paste", "  -> OK"]
    return r


def test_full_loop():
    async def run():
        mem = _mem()
        await mem.startup()
        worked = ["Use browser_paste for code, not browser_type"]

        # cold start
        assert await mem.recall(TASK, depth=0) == ""

        # run A: verified success -> lessons written but quarantined (candidate). The verified
        # episode anchor may now surface (metric-based, trustworthy), but the tip must NOT yet.
        await mem.on_run_finished(await _record(mem, "A"), verdict(9, True, worked=worked),
                                  verify_text="... Accepted ...", current_url="https://leetcode.com/x")
        assert "browser_paste" not in await mem.recall(TASK, depth=0)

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


def test_success_signal_from_skill_frontmatter():
    async def run():
        cfg = temp_settings()
        d = cfg.skills_dir / "herbalife-training"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            "---\nname: herbalife-training\nsuccess_signal: course complete\n"
            "description: >-\n  Finish the training.\n---\n# Herbalife\n## Steps\n1. do it\n")
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()

        # the declared signal is what the INDEPENDENT verifier checks against the live page
        assert mem._success_signals("herbalife.com", "herbalife-training") == ["course complete"]
        v, _ = await mem.verify_success("herbalife.com", "herbalife-training",
                                        "... Course Complete ...", "https://x")
        assert v is True
        # a live page that lacks the phrase is NOT accepted as success (anti-hallucination)
        v2, _ = await mem.verify_success("herbalife.com", "herbalife-training", "still on slide 4", "https://x")
        assert v2 is False

        # editing the signal on disk re-indexes on next startup
        (d / "SKILL.md").write_text(
            "---\nname: herbalife-training\nsuccess_signal: all done\n"
            "description: >-\n  Finish the training.\n---\n# Herbalife\n## Steps\n1. do it\n")
        await mem.startup()
        assert mem._success_signals("herbalife.com", "herbalife-training") == ["all done"]
        await mem.close()

    asyncio.run(run())


def test_qa_verifier_fallback_when_no_signal():
    async def run():
        cfg = temp_settings()
        # a skill with a ## Verification section but NO crisp signal -> QA verifier decides
        write_skill(cfg, "some-course", description="finish the course",
                    verification="The final page shows a completion certificate.")

        class QALLM(FakeLLM):
            def __init__(self, passed):
                self._passed = passed

            async def complete_json(self, messages, temperature=0.1):
                return {"passed": self._passed, "reason": "test"}

        for passed in (True, False):
            mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=QALLM(passed))
            await mem.startup()
            v, method = await mem.verify_success("acme.com", "some-course",
                                                 "Certificate of completion", "https://acme.com/done")
            assert v is passed and method == "qa-text"      # independent QA ruled on the live page
            await mem.close()

        # QA disabled -> unknown (falls back to the stricter judge-only bar)
        cfg.qa_verify = False
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=QALLM(True))
        await mem.startup()
        v, method = await mem.verify_success("acme.com", "some-course", "done", "https://x")
        assert v is None
        await mem.close()

    asyncio.run(run())


def test_subagent_recall_is_empty():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        assert await mem.recall(TASK, depth=1) == ""  # subagents get no recall block
        await mem.close()

    asyncio.run(run())


def test_recall_surfaces_selectors_and_episode():
    async def run():
        mem = _mem()
        await mem.startup()
        # a verified run anchors the domain for this intent (recall resolves domain from history)
        await mem.on_run_finished(await _record(mem, "A"), verdict(9, True),
                                  verify_text="Accepted", current_url="https://leetcode.com/x")
        await mem.record_action("leetcode.com", "browser_click", "#submit", True)

        block = await mem.recall(TASK, depth=0)
        assert "#submit" in block                       # metric-based selector recall
        assert "browser_click" in block
        assert "prior verified success" in block.lower()  # episode anchor (domain resolved)
        await mem.close()

    asyncio.run(run())


def test_recent_runs_persists_trajectory_and_provenance():
    async def run():
        mem = MemorySystem(temp_settings(), logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        rec = await _record(mem, "A")
        rec.skill_slug, rec.skill_version = "leetcode-daily-optimal", 2
        await mem.on_run_finished(rec, verdict(9, True),
                                  verify_text="Accepted", current_url="https://leetcode.com/x")

        intent = await mem.classify_task(TASK)
        rows = mem.store.recent_runs(intent)
        assert len(rows) == 1
        assert "browser_paste" in (rows[0]["trajectory"] or "")   # full trace persisted queryably
        assert rows[0]["cost"] and rows[0]["cost"] > 0            # cost scalar stored
        assert rows[0]["skill_slug"] == "leetcode-daily-optimal"  # provenance for A/B
        assert rows[0]["skill_version"] == 2
        assert mem.store.runs_for_skill("leetcode-daily-optimal", 2)
        await mem.close()

    asyncio.run(run())


def test_evidence_weighting_of_recalled_lessons():
    async def run():
        mem = _mem()
        await mem.startup()
        worked = ["Use browser_paste for code, not browser_type"]
        # two verified runs promote the tip to active
        for sid in ("A", "B"):
            await mem.on_run_finished(await _record(mem, sid), verdict(9, True, worked=worked),
                                      verify_text="Accepted", current_url="https://leetcode.com/x")

        # recall surfaces AND records the active lesson (simulating the next run using it)
        assert "browser_paste" in await mem.recall(TASK, depth=0)
        assert mem._recalled_lesson_ids
        lid = mem._recalled_lesson_ids[0]
        before = mem.store.conn.execute(
            "SELECT confidence, contradictions FROM lessons WHERE id=?", (lid,)).fetchone()

        # a genuine FAILURE that leaned on the recalled lesson erodes its confidence
        fail = await _record(mem, "F")
        fail.success = False
        await mem.on_run_finished(fail, verdict(2, False),
                                  verify_text="Wrong Answer", current_url="https://leetcode.com/x")
        after = mem.store.conn.execute(
            "SELECT confidence, contradictions FROM lessons WHERE id=?", (lid,)).fetchone()
        assert after["contradictions"] == before["contradictions"] + 1
        assert after["confidence"] < before["confidence"]
        await mem.close()

    asyncio.run(run())


def test_verified_success_survives_unavailable_judge():
    async def run():
        mem = _mem()
        await mem.startup()
        # judge couldn't be parsed -> low default score + available=False, but the run IS verified
        v = verdict(5, True, worked=["use browser_paste for code"])
        v["available"] = False
        await mem.on_run_finished(await _record(mem, "A"), v,
                                  verify_text="Accepted", current_url="https://leetcode.com/x")

        assert mem.store.conn.execute(
            "SELECT verified FROM runs WHERE run_id='A'").fetchone()["verified"] == 1
        # eligible path ran (verifier overrode the broken judge): the what_worked tip was written
        assert mem.store.conn.execute("SELECT COUNT(*) c FROM lessons").fetchone()["c"] >= 1
        await mem.close()

    asyncio.run(run())


def test_resolve_intent_prefers_loaded_skill_then_judge_label():
    async def run():
        cfg = temp_settings()
        write_skill(cfg, "leetcode-daily-optimal", domain="leetcode.com", signal="accepted")
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()

        # 1) the loaded skill wins — a verbose/re-worded prompt still maps to the skill's intent
        assert mem.resolve_intent(("leetcode-daily-optimal", 1), "something-else") == "leetcode-daily-optimal"
        # an auto-skill slug resolves to its base intent (unified human/auto learning)
        mem.store.upsert_skill_index(slug="foo-auto", name="foo (auto)", description="d",
                                     domain="", intent="foo", auto=1, status="candidate", version=1)
        assert mem.resolve_intent(("foo-auto", 2), None) == "foo"
        # 2) no skill loaded -> the judge's canonical label
        assert mem.resolve_intent(None, "Leetcode Daily") == "leetcode-daily"
        # 3) nothing usable -> None (caller falls back to classifying the raw task)
        assert mem.resolve_intent(None, None) is None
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
