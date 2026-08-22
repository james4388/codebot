"""Agent tool registry.

Every tool returns a typed :class:`ToolResult`. A single wrapper (:meth:`_wrap`)
handles the cross-cutting concerns: serialize browser access, detect page
navigation to abort a broken chain, feed selector outcomes to the memory layer,
record metrics, honor mid-run interrupts, and truncate output for the model.
"""

from __future__ import annotations

import asyncio
import functools
import json
from typing import Literal

from ..results import ToolResult
from ..session import AgentState, RunContext

try:
    from google.adk.tools import FunctionTool
except ImportError:  # pragma: no cover
    FunctionTool = None

# Bookkeeping / meta tools — free housekeeping (planning, notes, looking), not task work.
# Excluded from the tool-call count and cost so the judge/metrics don't penalize using them.
META_TOOLS = {
    "update_memory", "take_note", "review_notes", "manage_task_list", "load_skill",
    "browser_request_visual", "browser_list_tabs", "ask_user",
}

# Tools that are expected to change the URL — navigation past them is not a failure.
_NAV_TOOLS = {"browser_goto", "browser_switch_tab", "browser_close_tab"}
# Tools exempt from chain-abort (they must run even after a prior failure).
_ABORT_EXEMPT = {"browser_request_visual", "finish_task", "ask_user"}
# (tool -> which kwarg carries the selector) for the selector-success cache.
_SELECTOR_ARG = {
    "browser_click": "selector", "browser_type": "selector",
    "browser_paste": "selector", "browser_extract_html": "selector",
    "browser_select_option": "selector", "browser_upload_file": "selector",
}


class CodebotToolsRegistry:
    def __init__(self, run_ctx: RunContext, state: AgentState, depth: int,
                 invoke_subagent_callback=None):
        self.ctx = run_ctx
        self.browser = run_ctx.browser
        self.memory = run_ctx.memory
        self.state = state
        self.depth = depth
        self.invoke_subagent_callback = invoke_subagent_callback
        self.tool_lock = asyncio.Lock()

    # --- browser tools -----------------------------------------------------
    async def browser_goto(self, url: str) -> ToolResult:
        """Navigate to a URL."""
        ok, err = await self.browser.go_to(url)
        return ToolResult.success() if ok else ToolResult.fail(err)

    async def browser_click(self, selector: str) -> ToolResult:
        """Click an element by its CSS selector. If it fails, try browser_click_text instead. Never use jQuery `:contains()` — it is invalid; use Playwright's `:has-text('...')`, or browser_click_text to click by visible text. For an icon/element without text, find it first with browser_search_elements."""
        ok, msg = await self.browser.smooth_click(selector)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_click_xy(self, x: float, y: float) -> ToolResult:
        """Click at pixel (x,y) as measured on the screenshot you were shown; reports which element was hit. Last resort for canvas/captcha — selectors are far more reliable, so prefer browser_search_elements + browser_click. If it reports a miss or a non-interactive hit, switch to a selector."""
        ok, msg = await self.browser.smooth_click_xy(x, y)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_click_text(self, text: str) -> ToolResult:
        """Click an element by its visible text content."""
        ok, msg = await self.browser.smooth_click_text(text)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_type(self, selector: str, text: str) -> ToolResult:
        """Type text into an element found by CSS selector. Do NOT use this for large code blocks in web editors (e.g. LeetCode's Monaco) — it triggers bracket auto-complete and corrupts formatting; use browser_paste for code."""
        ok = await self.browser.smooth_type(selector, text)
        return ToolResult.success() if ok else ToolResult.fail(f"Failed to type in '{selector}'")

    async def browser_paste(self, selector: str, text: str) -> ToolResult:
        """Paste a large block of text/code into an element. Use this (NOT browser_type) for code in web editors like Monaco/LeetCode — it dispatches a real paste event and bypasses the auto-indent/bracket-completion that would corrupt the code."""
        ok = await self.browser.smooth_paste(selector, text)
        return ToolResult.success() if ok else ToolResult.fail(f"Failed to paste in '{selector}'")

    async def browser_drag_and_drop(self, source_selector: str, target_selector: str) -> ToolResult:
        """Drag an element and drop it onto another element."""
        ok, msg = await self.browser.smooth_drag_and_drop(source_selector, target_selector)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_select_option(self, selector: str, option: str) -> ToolResult:
        """Select an option in a dropdown (<select>) by its visible label. Use this for native dropdowns — their option list is drawn by the OS, so browser_click / browser_click_text / coordinates CANNOT reach the options. Pass the <select>'s selector and the option's visible text (e.g. option='Irresponsible AI use'); matching is forgiving. If the element is a custom (non-<select>) dropdown, this tells you to open it with browser_click then browser_click_text the option instead."""
        ok, msg = await self.browser.select_option(selector, option)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_read_form(self, selector: str = "") -> ToolResult:
        """Read a form before filling it: returns JSON for every control — its selector, label, type, current value, required flag, and (for dropdowns) the available options. Optionally pass a container CSS selector to scope to one form. Use this to learn the exact selectors and option labels, then call browser_fill_form."""
        data = await self.browser.read_form(selector)
        fields = data.get("fields", [])
        if not fields:
            return ToolResult.fail("No form fields found. Try browser_read_page or browser_search_elements instead.")
        return ToolResult.success(json.dumps(fields))

    async def browser_fill_form(self, fields: dict[str, str]) -> ToolResult:
        """Fill several form fields in ONE call. `fields` maps each control's CSS selector to the value to set, e.g. {"#name": "Jane", "select[name='dept']": "Engineering", "#agree": "true"}. The element kind is auto-detected: text/textarea is typed, a <select> is set to the option whose label matches the value, and a checkbox/radio is toggled by a truthy value ("true"/"yes"/"check"). Get exact selectors and option labels first with browser_read_form. Reports per-field success."""
        if not fields:
            return ToolResult.fail("No fields given. Pass a mapping of CSS selector -> value.")
        results = await self.browser.fill_form(fields)
        for r in results:  # feed each field's outcome to the selector-success cache
            try:
                await self.memory.record_action(
                    self.browser.current_domain, "browser_fill_form", str(r["selector"]), bool(r["ok"]))
            except Exception:
                pass
        ok_n = sum(1 for r in results if r["ok"])
        lines = [f"{'OK  ' if r['ok'] else 'FAIL'} {r['selector']}: {r['detail']}" for r in results]
        body = f"Filled {ok_n}/{len(results)} fields.\n" + "\n".join(lines)
        return ToolResult.success(body) if ok_n else ToolResult.fail(body)

    async def browser_upload_file(self, selector: str, file_path: str) -> ToolResult:
        """Upload a local file to a file input or Upload button (e.g. an expense receipt). `selector` = the <input type=file> or the Upload button; `file_path` = absolute path (~ ok, commas for multiple). Use this instead of clicking Upload yourself — a click can't pick a file from the OS dialog."""
        ok, msg = await self.browser.upload_file(selector, file_path)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_scroll(self, direction: Literal["up", "down"], amount: int) -> ToolResult:
        """Scroll the page up or down by a pixel amount. Useful to reveal hidden/off-screen elements."""
        ok = await self.browser.scroll(direction, amount)
        return ToolResult.success() if ok else ToolResult.fail("Failed to scroll")

    async def browser_run_js(self, script: str) -> ToolResult:
        """Run Javascript in the (main frame of the) page and return the stringified result. NEVER use this to dump large arrays of elements/links/DOM — it will blow up your context window and crash the session; use browser_search_elements to find specific elements instead."""
        return ToolResult.success(await self.browser.run_js(script))

    async def browser_extract_html(self, selector: str) -> ToolResult:
        """Get the inner HTML of the first element matching the CSS selector."""
        res = await self.browser.extract_html(selector)
        return ToolResult.fail(res) if res.startswith("Failed") else ToolResult.success(res)

    async def browser_read_page(self) -> ToolResult:
        """Read and return all visible text on the current page. Prefer this over screenshots for text states."""
        return ToolResult.success(await self.browser.read_page_text())

    async def browser_search_elements(self, keywords: list[str]) -> ToolResult:
        """Search visible elements by a list of keywords (matches text, aria-labels, and selectors). Prefer this over browser_get_interactables when you know what you are looking for. Each result has a `visible` flag: true = on-screen and clickable, false = off-screen or COVERED by something on top (e.g. a modal) — clicking it would miss, so close the overlay or scroll first. Results are ordered visible-first, then frontmost, and stacked duplicates of one control are collapsed to a single entry, so prefer the FIRST match."""
        return ToolResult.success(json.dumps(await self.browser.search_elements(keywords)))

    async def browser_get_interactables(self, limit: int = 50, offset: int = 0) -> ToolResult:
        """List ALL interactive elements (paginated with limit/offset). Token-heavy — use only as a last resort when browser_search_elements cannot find what you need. Each result has a `visible` flag (false = off-screen or covered by an overlay); results are ordered visible-first then frontmost, so prefer the earliest visible match."""
        items = await self.browser.get_interactables()
        total = len(items)
        page = json.dumps(items[offset:offset + limit])
        if total > limit:
            hint = (f"Showing items {offset + 1}-{min(offset + limit, total)} of {total}. "
                    f"Call again with offset={offset + limit} for more.\n")
            return ToolResult.success(hint + page)
        return ToolResult.success(page)

    async def browser_wait(self, seconds: float) -> ToolResult:
        """Wait N seconds for the page to settle. Use between chained actions."""
        await self.browser.wait(seconds)
        return ToolResult.success(f"Waited {seconds} seconds.")

    async def browser_wait_for_condition(
            self, selector: str,
            state: Literal["attached", "detached", "visible", "hidden"] = "visible",
            timeout: int = 10000) -> ToolResult:
        """Wait for an element to reach a given state."""
        ok, msg = await self.browser.wait_for_condition(selector, state, timeout)
        return ToolResult.success(msg) if ok else ToolResult.fail(msg)

    async def browser_observe_changes(self, timeout: int = 15000) -> ToolResult:
        """Observe DOM text changes over a period, returning added/removed text."""
        return ToolResult.success(json.dumps(await self.browser.observe_changes(timeout)))

    async def browser_list_tabs(self) -> ToolResult:
        """List all open tabs with their index, title, URL, and which one is active. Use this to find the right index before browser_switch_tab."""
        return ToolResult.success(await self.browser.get_tabs_info())

    async def browser_switch_tab(self, index: int) -> ToolResult:
        """Switch to a different open tab by index (see browser_list_tabs for indices)."""
        ok = await self.browser.switch_tab(index)
        if ok:
            return ToolResult.success(f"Switched to tab {index} ({self.browser.get_url()})")
        return ToolResult.fail(f"Failed to switch to tab {index}. Call browser_list_tabs to see valid indices.")

    async def browser_close_tab(self, index: int | None = None) -> ToolResult:
        """Close the current tab, or a specific tab by index (None = current)."""
        ok = await self.browser.close_tab(index)
        return ToolResult.success() if ok else ToolResult.fail("Failed to close tab")

    async def browser_request_visual(self) -> ToolResult:
        """Request a screenshot; your turn ends and the screenshot arrives as the next message. Call nothing else after this."""
        self.state.request_visual_next_turn = True
        return ToolResult.success("Screenshot requested. Your turn ends now; the screenshot will be the next message.")

    # --- agent-control tools ----------------------------------------------
    async def load_skill(self, title: str) -> ToolResult:
        """Load the detailed steps of a skill by its title."""
        try:
            self.state.loaded_skill = self.memory.resolve_skill_ref(title)
        except Exception:
            pass
        return ToolResult.success(await self.memory.get_skill(title))

    async def update_memory(self, memory: str) -> ToolResult:
        """Overwrite your short scratchpad (one line, shown every turn) with your CURRENT progress/state (e.g. 'on slide 4 of 9'). To accumulate facts for a summary, use take_note instead."""
        self.state.scratchpad = memory
        return ToolResult.success("Memory updated successfully.")

    async def take_note(self, note: str) -> ToolResult:
        """Append a fact/learning to your notebook, stored OUTSIDE your context (retrieve later with review_notes). Record things as you go on a long task so you can summarize accurately at the end."""
        self.state.notes.append(note)
        try:
            path = self.ctx.config.logs_dir / f"notes_{self.ctx.session_id}.md"
            with path.open("a", encoding="utf-8") as f:
                f.write(f"- {note}\n")
        except Exception:
            pass
        return ToolResult.success(f"Note saved ({len(self.state.notes)} notes in your notebook so far).")

    async def review_notes(self, page: int = 1) -> ToolResult:
        """Return your notebook to review before writing a summary. Usually returns everything at once; only a very long notebook is split into pages — a footer then tells you to call review_notes(page=2) for the rest."""
        notes = self.state.notes
        if not notes:
            return ToolResult.success("Your notebook is empty — you have not taken any notes yet.")
        budget = 3500  # keep each page under the tool-result truncation limit
        pages, cur, cur_len = [], [], 0
        for i, n in enumerate(notes, 1):
            line = f"{i}. {n}"
            if cur and cur_len + len(line) > budget:
                pages.append(cur)
                cur, cur_len = [], 0
            cur.append(line)
            cur_len += len(line) + 1
        if cur:
            pages.append(cur)
        page = max(1, min(page, len(pages)))
        header = f"YOUR NOTEBOOK ({len(notes)} notes"
        header += f", page {page}/{len(pages)}):\n" if len(pages) > 1 else "):\n"
        footer = (f"\n\n[MORE NOTES: call review_notes(page={page + 1}) for the rest before you summarize.]"
                  if page < len(pages) else "")
        return ToolResult.success(header + "\n".join(pages[page - 1]) + footer)

    async def manage_task_list(self, action: Literal["add", "complete", "view"],
                               task: str = "") -> ToolResult:
        """Manage your checklist: 'add' a task, 'complete' a task (matched by exact text), or 'view' the current list."""
        tl = self.state.task_list
        if action == "add":
            tl.append({"task": task, "status": "pending"})
            return ToolResult.success(f"Added task: {task}")
        if action == "complete":
            for t in tl:
                if t["task"] == task:
                    t["status"] = "completed"
                    return ToolResult.success(f"Completed task: {task}")
            return ToolResult.fail(f"Task not found: {task}")
        if action == "view":
            if not tl:
                return ToolResult.success("Task list is empty.")
            lines = ["CURRENT TASK LIST:"]
            for i, t in enumerate(tl, 1):
                lines.append(f"{i}. {'[x]' if t['status'] == 'completed' else '[ ]'} {t['task']}")
            return ToolResult.success("\n".join(lines))
        return ToolResult.fail("Invalid action. Use 'add', 'complete', or 'view'.")

    async def ask_user(self, question: str) -> ToolResult:
        """Ask the user a question when stuck or needing guidance."""
        self.ctx.log.print(f"\a\n[bold yellow][AGENT ASKS]: {question}[/bold yellow]")
        await self._notify("Codebot", "The agent is waiting for your input!")
        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(
            None, self.ctx.log.input, "[bold cyan]Your answer (or 'done' if you handled it): [/bold cyan]"
        )
        return ToolResult.success(f"User replied: {answer}")

    async def type_credential(self, domain: str, field: str, selector: str = None) -> ToolResult:
        """Securely type a stored credential (value never enters your context)."""
        import os
        cred_file = self.ctx.config.credentials_path
        try:
            if not cred_file.exists():
                cred_file.write_text(json.dumps(
                    {"leetcode.com": {"username": "your_email", "password": "your_password"}}, indent=2))
                return ToolResult.fail(f"{cred_file} was created. Ask the user to fill it out and retry.")
            creds = json.loads(cred_file.read_text())
            if domain not in creds or field not in creds[domain]:
                return ToolResult.fail(f"No {field} found for {domain} in {cred_file.name}.")
            val = creds[domain][field]
            if selector:
                focused = False
                for loc in await self.browser.page.locator(selector).all():
                    if await loc.is_visible():
                        await loc.focus()
                        focused = True
                        break
                if not focused:
                    return ToolResult.fail(f"Could not find a visible element for selector {selector}")
            await self.browser.unlock_user_input()
            await self.browser.page.keyboard.type(val, delay=50)
            await asyncio.sleep(0.5)
            await self.browser.lock_user_input()
            return ToolResult.success(f"Typed {field} securely (value hidden).")
        except Exception as e:  # noqa: BLE001
            return ToolResult.fail(f"Error typing credential: {e}")

    async def finish_task(self, summary: str, verification_proof: str) -> ToolResult:
        """Mark the task complete. `summary` MUST be the exact requested output; `verification_proof` MUST explain how you verified success."""
        self.state.task_complete = True
        self.state.summary = summary
        self.state.verification_proof = verification_proof
        return ToolResult.success("Task marked as complete.")

    async def invoke_subagent(self, role: str, persona: str, task: str) -> ToolResult:
        """Delegate a subtask to a specialized subagent. Returns the subagent's final summary."""
        if not self.invoke_subagent_callback:
            return ToolResult.fail("invoke_subagent_callback is not set.")
        result = await self.invoke_subagent_callback(role, persona, task)
        return ToolResult.success(result)

    # --- helpers -----------------------------------------------------------
    async def _notify(self, title: str, message: str) -> None:
        import sys
        if sys.platform != "darwin":
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                "osascript", "-e", f'display notification "{message}" with title "{title}"',
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()
        except Exception:
            pass

    def _wrap(self, func):
        name = func.__name__
        cfg = self.ctx.config

        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> str:
            # 1) chain-abort short-circuit
            if self.state.abort_chain and name not in _ABORT_EXEMPT:
                return ("Aborted: a previous tool call this turn failed or navigated the page, "
                        "so remaining chained actions were skipped.")

            old_url = self.browser.page.url if self.browser.page else "unknown"
            async with self.tool_lock:
                result: ToolResult = await func(*args, **kwargs)
            new_url = self.browser.page.url if self.browser.page else "unknown"

            # 2) navigation / new-tab detection -> abort the rest of the chain
            expected_nav = name in _NAV_TOOLS
            navigated = (old_url != new_url and old_url != "unknown" and new_url != "unknown"
                         and not expected_nav)
            new_tab = getattr(self.browser, "new_tab_opened", False) and not expected_nav
            if expected_nav:
                self.browser.new_tab_opened = False

            if not result.ok or navigated or new_tab:
                self.state.abort_chain = True

            body = result.to_agent_text(cfg.max_tool_result_chars)
            if (navigated or new_tab) and result.ok:
                body += (f"\n[SYSTEM NOTIFICATION]: page state changed (URL now {new_url} or a new tab "
                         "opened). Remaining chained actions were skipped so you can inspect the new page.")
            if getattr(self.browser, "new_tab_opened", False):
                self.browser.new_tab_opened = False
                idx = self.browser.new_tab_index()
                if idx is not None:
                    try:
                        new_tab_url = self.browser.open_pages[idx].url
                    except Exception:
                        new_tab_url = "?"
                    body += (f"\n[SYSTEM NOTIFICATION]: a new tab/popup opened at index {idx} "
                             f"({new_tab_url}). You are still on the OLD tab — call "
                             f"browser_switch_tab(index={idx}) to switch to it before interacting.")
                else:
                    body += ("\n[SYSTEM NOTIFICATION]: a new tab/popup opened but you are still on the OLD tab. "
                             "Call browser_list_tabs to see the exact indices, then browser_switch_tab to switch.")

            # (Ctrl-C is handled by the runner's pause handler, which clears the interrupt
            # on resume — we never touch the flag here, so the run pauses/halts predictably.)

            # 4) selector-success cache (feeds recall's "known-good selectors" hints)
            sel_arg = _SELECTOR_ARG.get(name)
            if sel_arg:
                sel = kwargs.get(sel_arg) or (args[0] if args else None)
                if sel:
                    try:
                        await self.memory.record_action(self.browser.current_domain, name, str(sel), result.ok)
                    except Exception:
                        pass

            # 5) metrics + logging
            ml = self.state.metrics
            if ml:
                if not result.ok:
                    ml.errors_encountered += 1
                if name == "ask_user":
                    ml.human_interventions += 1
                ml.note_domain(self.browser.current_domain)
                ml.log_event("tool_result", {"tool": name, "is_error": not result.ok, "preview": body[:400]})
            if self.ctx.struct_log:
                self.ctx.struct_log.info("tool_result", tool=name, ok=result.ok, url=new_url)

            # 6) show the tool result in the console (truncated for readability; the
            #    full body still goes to the agent and the session log).
            from rich.markup import escape
            color = "green" if result.ok else "red"
            console_body = body if len(body) <= 1500 else body[:1500] + " …[truncated in console]"
            self.ctx.log.print(f"[{color}][TOOL RESULT] {name}:[/{color}] {escape(console_body)}\n"
                               f"[dim]url: {new_url}[/dim]")
            return body

        return wrapper

    def get_tools_list(self):
        methods = [
            self.browser_goto, self.browser_click, self.browser_click_xy, self.browser_click_text,
            self.browser_type, self.browser_paste, self.browser_select_option, self.browser_read_form,
            self.browser_fill_form, self.browser_upload_file, self.browser_drag_and_drop, self.browser_scroll,
            self.browser_run_js, self.browser_extract_html, self.browser_read_page,
            self.browser_search_elements, self.browser_get_interactables, self.browser_wait,
            self.browser_wait_for_condition, self.browser_observe_changes, self.browser_list_tabs,
            self.browser_switch_tab, self.browser_close_tab, self.browser_request_visual,
            self.load_skill, self.update_memory, self.take_note, self.review_notes,
            self.manage_task_list, self.ask_user, self.type_credential, self.finish_task,
        ]
        if self.depth < self.ctx.config.max_depth:
            methods.append(self.invoke_subagent)
        wrapped = [self._wrap(m) for m in methods]
        return [FunctionTool(func=w) for w in wrapped] if FunctionTool else wrapped
