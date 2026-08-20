"""System-prompt construction.

Kept deliberately terse for small local models with limited context: one line per
behavioral rule, per-tool guidance lives in the tool docstrings, and the recalled
lessons block is injected by the self-improvement subsystem (see :mod:`codebot.memory`).
"""

from __future__ import annotations

BASE_RULES = """You are an autonomous browser agent. Accomplish the user's task with the tools; each tool's own description says how to use it.

Rules:
- VISION is on-demand: you cannot see the page until you call browser_request_visual (your turn ends, the screenshot arrives next) or browser_read_page (text — cheaper, prefer it for success/error messages).
- WAIT: put browser_wait between chained actions; after anything that loads a page, stop and verify next turn. A failed or navigating tool aborts the rest of your chain.
- Don't loop: if a call fails twice, change approach — never repeat the same call. Once you decide, emit the tool call, not more text.
- TABS: a click may open a new tab while you stay on the old one; switch using the index from the notification or browser_list_tabs.
- MEMORY: update_memory = one short status line (shown every turn). take_note appends to a notebook kept OUT of context — record facts as you go, then review_notes before finishing to write a summary.
- SKILLS: check the Available skills list first; if one fits, load_skill it before acting."""

ORCHESTRATOR_DIRECTIVE = """You are the Orchestrator: you drive the browser and delegate hard thinking to subagents.
- FIRST call manage_task_list to make a short plan with generalized step names (Authentication, Navigation, Problem Solving); mark items done as you go.
{task_list}
- Do simple UI actions (click, type, scroll) yourself.
- Do NOT solve algorithms or deep analysis yourself: extract the problem text and invoke_subagent with a role, a persona, and a strict task stating the EXACT output format to return via finish_task (e.g. "raw Python class only, no markdown or explanation"). Tell it not to touch the UI — you handle that."""

SUBAGENT_DIRECTIVE = """You are a Subagent. Role: {role}. Persona: {persona}.
Focus ONLY on your task; do not take UI actions unless told. When done, call finish_task with the EXACT output requested (e.g. raw code — no markdown fences, no filler, no placeholders)."""


def _format_task_list(task_list: list[dict]) -> str:
    if not task_list:
        return "\nCURRENT CHECKLIST:\n(No tasks added yet. You MUST create a checklist.)\n"
    lines = ["\nCURRENT CHECKLIST:"]
    for i, t in enumerate(task_list, 1):
        mark = "[x]" if t["status"] == "completed" else "[ ]"
        lines.append(f"{i}. {mark} {t['task']}")
    return "\n".join(lines) + "\n"


def build_system_prompt(*, depth: int, role: str, persona: str, max_depth: int,
                        skills_context: str, scratchpad: str, task_list: list[dict],
                        recalled_memory: str) -> str:
    if depth == 0:
        directive = ORCHESTRATOR_DIRECTIVE.format(task_list=_format_task_list(task_list))
    else:
        directive = SUBAGENT_DIRECTIVE.format(role=role, persona=persona)
        if depth < max_depth:
            directive += "\nIf your task is too complex, you may delegate sub-tasks via `invoke_subagent`."

    memory_block = f"\nSCRATCHPAD:\n{scratchpad}\n" if scratchpad else ""
    recall_block = ""
    if recalled_memory:
        recall_block = f"\n=== LESSONS FROM YOUR PAST RUNS (trust but verify) ===\n{recalled_memory}\n"

    return f"""{BASE_RULES}

{directive}
{memory_block}{recall_block}
{skills_context}
"""
