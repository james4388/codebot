"""Dropdown-select + form read/fill tools: option matching and registry wiring."""

from __future__ import annotations

import asyncio

from codebot.agent.tools import CodebotToolsRegistry
from codebot.browser.manager import BrowserManager
from codebot.memory.system import MemorySystem
from codebot.session import AgentState, RunContext

from .conftest import FakeLLM, temp_settings


class DummyBrowser:
    page = None
    current_domain = ""
    new_tab_opened = False


_OPTIONS = [
    {"value": "", "label": "Select one.", "index": 0},
    {"value": "resp", "label": "Responsible AI use", "index": 1},
    {"value": "irr", "label": "Irresponsible AI use", "index": 2},
]


def test_match_option_ladder():
    m = BrowserManager._match_option
    # exact visible label (the real failing case) resolves to the right index, not the placeholder
    assert m(_OPTIONS, "Irresponsible AI use")["index"] == 2
    # case-insensitive + surrounding whitespace
    assert m(_OPTIONS, "  irresponsible ai use ")["index"] == 2
    # partial (model passed a shortened label)
    assert m(_OPTIONS, "Irresponsible")["index"] == 2
    # match by the option's value attribute
    assert m(_OPTIONS, "resp")["index"] == 1
    # the empty-value placeholder is never chosen by a partial/value probe
    assert m(_OPTIONS, "xyz") is None
    # a blank request matches nothing (don't silently pick the placeholder)
    assert m(_OPTIONS, "") is None


def test_collapse_stacks_dedupes_and_keeps_best_target():
    # The reported case: one visible control (a div>span>button nest) shows up as 5 near-identical
    # matches at ~(790, 656). Only the interactive, visible node should survive.
    TXT = "Yes, draft termination letters for all 23 employee"
    stack = [
        {"selector": "a", "text": TXT, "role": "", "disabled": False, "visible": True, "x": 780, "y": 656, "area": 9000, "z": 0},
        {"selector": "b", "text": TXT, "role": "", "disabled": False, "visible": True, "x": 793, "y": 656, "area": 8000, "z": 0},
        {"selector": "c", "text": TXT, "role": "button", "disabled": False, "visible": True, "x": 793, "y": 656, "area": 8500, "z": 0},
        {"selector": "d", "text": TXT, "role": "", "disabled": False, "visible": True, "x": 793, "y": 656, "area": 7000, "z": 0},
        {"selector": "e", "text": TXT, "role": "", "disabled": False, "visible": True, "x": 790, "y": 656, "area": 6000, "z": 0},
        # an unrelated element far away is preserved
        {"selector": "z", "text": "I need to analyze employee data", "role": "", "disabled": False, "visible": True, "x": 790, "y": 208, "area": 5000, "z": 0},
    ]
    out = BrowserManager._collapse_stacks(stack)
    term = [r for r in out if r["text"] == TXT]
    assert len(term) == 1 and term[0]["selector"] == "c"   # the interactive (role=button) node wins
    assert any(r["selector"] == "z" for r in out)          # distinct control untouched


def test_collapse_keeps_clickable_wrapper_when_no_aria_role():
    # Storyline/SCORM "Submit": a cursor:pointer <div> wrapping an inert <span>, NO ARIA role on
    # either. The span is smaller, so a size-only tiebreak would keep it and hide the real click
    # target. The clickable wrapper (topmost hit) must win instead.
    TXT = "Submit"
    stack = [
        {"selector": "wrapper", "text": TXT, "role": "", "disabled": False, "visible": True,
         "x": 790, "y": 508, "area": 6000, "z": 0, "clickable": True, "topHit": True},
        {"selector": "innerspan", "text": TXT, "role": "", "disabled": False, "visible": True,
         "x": 790, "y": 508, "area": 900, "z": 0, "clickable": False, "topHit": False},
    ]
    out = BrowserManager._collapse_stacks(stack)
    assert len(out) == 1 and out[0]["selector"] == "wrapper"


def test_collapse_prefers_visible_and_never_merges_blank_icons():
    TXT = "Close"
    # same text + same point, but one copy is covered by a modal (visible False) -> keep the visible one
    pair = [
        {"selector": "hidden", "text": TXT, "role": "button", "disabled": False, "visible": False, "x": 100, "y": 100, "area": 400, "z": 0},
        {"selector": "shown", "text": TXT, "role": "button", "disabled": False, "visible": True, "x": 102, "y": 100, "area": 400, "z": 5},
    ]
    out = BrowserManager._collapse_stacks(pair)
    assert len(out) == 1 and out[0]["selector"] == "shown"
    # two blank-text icons at different spots must both survive (can't tell dupes from distinct icons)
    icons = [
        {"selector": "i1", "text": "", "role": "", "disabled": False, "visible": True, "x": 10, "y": 10, "area": 100, "z": 0},
        {"selector": "i2", "text": "", "role": "", "disabled": False, "visible": True, "x": 12, "y": 10, "area": 100, "z": 0},
    ]
    assert len(BrowserManager._collapse_stacks(icons)) == 2


def test_form_tools_are_registered_and_build_schemas():
    async def run():
        cfg = temp_settings()
        mem = MemorySystem(cfg, logger=lambda *a, **k: None, llm=FakeLLM())
        await mem.startup()
        ctx = RunContext(config=cfg, log=lambda *a, **k: None, browser=DummyBrowser(),
                         memory=mem, session_id="t", llm=FakeLLM())
        reg = CodebotToolsRegistry(ctx, AgentState(), depth=0)
        # get_tools_list wraps into FunctionTool (or bare wrappers if ADK is absent) —
        # either way this builds the dict[str, str] schema, catching signature regressions.
        tools = reg.get_tools_list()
        names = {getattr(t, "name", None) or getattr(getattr(t, "func", None), "__name__", "") for t in tools}
        assert {"browser_select_option", "browser_read_form", "browser_fill_form",
                "browser_upload_file"} <= names
        await mem.close()

    asyncio.run(run())
