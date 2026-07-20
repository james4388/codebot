import json
import asyncio
from typing import Optional

# We try to import FunctionTool, but some ADK versions might just accept raw functions in the tools list.
# We'll use FunctionTool if available, or fallback.
try:
    from google.adk.tools import FunctionTool
except ImportError:
    FunctionTool = None

class CodebotToolsRegistry:
    def __init__(self, browser_manager, skills_manager, shared_state):
        self.browser = browser_manager
        self.skills = skills_manager
        self.shared_state = shared_state
        # shared_state includes: 'memory', 'task_complete', 'summary', 'request_visual_next_turn'
        import asyncio
        self.tool_lock = asyncio.Lock()

    async def browser_goto(self, url: str) -> str:
        """Navigate to a URL"""
        success, err = await self.browser.go_to(url)
        return "Success" if success else f"Failed: {err}"

    async def browser_click(self, selector: str) -> str:
        """Click an element by its CSS selector"""
        success, err = await self.browser.smooth_click(selector)
        return err

    async def browser_click_xy(self, x: float, y: float) -> str:
        """Click an exact (x, y) coordinate on the screen. Very useful for clicking elements that are hard to select with CSS, like captcha boxes or complex canvases."""
        success, err = await self.browser.smooth_click_xy(x, y)
        return err

    async def browser_click_text(self, text: str) -> str:
        """Click an element by its visible text content"""
        success, err = await self.browser.smooth_click_text(text)
        return err

    async def browser_type(self, selector: str, text: str) -> str:
        """Type text into an element found by CSS selector"""
        success = await self.browser.smooth_type(selector, text)
        return "Success" if success else f"Failed to type in '{selector}'"

    async def browser_scroll(self, direction: str, amount: int) -> str:
        """Scroll the page up or down. direction must be 'up' or 'down'."""
        success = await self.browser.scroll(direction, amount)
        return "Success" if success else "Failed to scroll"

    async def browser_run_js(self, script: str) -> str:
        """Run arbitrary Javascript in the page and get the stringified result. Very powerful."""
        res = await self.browser.run_js(script)
        return res

    async def browser_extract_html(self, selector: str) -> str:
        """Get the inner HTML of the first element matching the CSS selector"""
        res = await self.browser.extract_html(selector)
        return res

    async def browser_search_elements(self, keywords: list) -> str:
        """Search for specific interactive elements on the page using a list of keywords. Matches against text, aria-labels, and selectors. Useful when the page has hundreds of elements and you know what you are looking for."""
        results = await self.browser.search_elements(keywords)
        return json.dumps(results)

    async def browser_get_interactables(self, limit: int = 50, offset: int = 0) -> str:
        """Extract a list of all interactive elements (buttons, links, inputs). Use limit and offset to paginate if the list is too long."""
        items = await self.browser.get_interactables()
        total = len(items)
        
        paginated = items[offset:offset+limit]
        res_json = json.dumps(paginated)
        
        if total > limit:
            return f"Showing items {offset+1} to {min(offset+limit, total)} of {total}. Call again with offset={offset+limit} to see more.\n{res_json}"
        return res_json

    async def browser_paste(self, selector: str, text: str) -> str:
        """Paste a large block of text/code directly into an element. Bypasses auto-indentation issues found in code editors."""
        success = await self.browser.smooth_paste(selector, text)
        return "Success" if success else f"Failed to paste in '{selector}'"

    async def load_skill(self, title: str) -> str:
        """Load the detailed steps of a specific skill by its title."""
        res = await self.skills.get_skill_details(title)
        return res

    async def ask_user(self, question: str) -> str:
        """Ask the user a question if you are stuck or need guidance"""
        print(f"\n[bold yellow][AGENT ASKS]: {question}[/bold yellow]")
        import asyncio
        loop = asyncio.get_event_loop()
        answer = await loop.run_in_executor(None, input, "Your answer (or 'done' if you handled it): ")
        return f"User replied: {answer}"

    async def finish_task(self, summary: str) -> str:
        """Call this when the task is fully complete"""
        self.shared_state['task_complete'] = True
        self.shared_state['summary'] = summary
        return "Task marked as complete."

    async def update_memory(self, memory: str) -> str:
        """Update your to-do list or memory. Use this to keep track of multi-step processes or important information you don't want to forget between steps."""
        self.shared_state['memory'] = memory
        return "Memory updated successfully."

    async def browser_request_visual(self) -> str:
        """Request a screenshot of the current page in the next turn. Use this if you are stuck and need visual confirmation of the layout."""
        self.shared_state['request_visual_next_turn'] = True
        return "Visual requested for next turn."

    async def type_credential(self, domain: str, field: str, selector: str = None) -> str:
        """Securely types a credential (username or password)."""
        cred_file = ".credentials.json"
        try:
            import os
            import json
            if not os.path.exists(cred_file):
                with open(cred_file, "w") as f:
                    json.dump({"leetcode.com": {"username": "your_email", "password": "your_password"}}, f, indent=2)
                return f"Failed: File {cred_file} created. Please ask the user to fill it out and try again."
            
            with open(cred_file, "r") as f:
                creds = json.load(f)
                if domain in creds and field in creds[domain]:
                    val = creds[domain][field]
                    
                    if selector:
                        try:
                            locators = await self.browser.page.locator(selector).all()
                            focused = False
                            for loc in locators:
                                if await loc.is_visible():
                                    await loc.focus()
                                    focused = True
                                    break
                            if not focused:
                                return f"Failed: Could not find any visible element for selector {selector}"
                        except Exception as e:
                            return f"Failed: Could not focus selector {selector} - {e}"
                            
                    await self.browser.unlock_user_input()
                    await self.browser.page.keyboard.type(val, delay=50)
                    await asyncio.sleep(0.5)
                    await self.browser.lock_user_input()
                    return f"Successfully typed {field} securely (value hidden)."
                else:
                    return f"Failed: No {field} found for {domain} in {cred_file}."
        except Exception as e:
            return f"Error typing credential: {e}"

    async def browser_wait(self, seconds: float) -> str:
        """Wait for a specified number of seconds to allow the page to load or animations to finish. Use this between chained actions if needed."""
        await self.browser.wait(seconds)
        return f"Waited {seconds} seconds."

    async def browser_wait_for_condition(self, selector: str, state: str = "visible", timeout: int = 10000) -> str:
        """Wait for an element to reach a specific state ('attached', 'detached', 'visible', 'hidden')."""
        success, msg = await self.browser.wait_for_condition(selector, state, timeout)
        return msg

    async def browser_observe_changes(self, timeout: int = 15000) -> str:
        """Observe DOM text changes over a period of time, returning text that was added and removed. Useful for monitoring UI state transitions without blowing up context window."""
        res = await self.browser.observe_changes(timeout)
        return json.dumps(res)

    async def browser_switch_tab(self, index: int) -> str:
        """Switch to a different open tab by index"""
        success = await self.browser.switch_tab(index)
        return "Success" if success else "Failed to switch tab"

    async def browser_close_tab(self, index: int = None) -> str:
        """Close the current tab or a specific tab by index. Send None for index to close current tab."""
        success = await self.browser.close_tab(index)
        return "Success" if success else "Failed to close tab"

    def get_tools_list(self):
        import functools
        def report_result(func):
            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                async with self.tool_lock:
                    res = await func(*args, **kwargs)
                res_str_full = str(res)
                
                if self.shared_state.get('interrupted'):
                    self.shared_state['interrupted'] = False
                    import asyncio
                    loop = asyncio.get_event_loop()
                    from rich.console import Console
                    console = Console()
                    new_instruction = await loop.run_in_executor(None, console.input, "\n[bold cyan]Enter new instruction (or press enter to skip): [/bold cyan]")
                    if new_instruction.strip():
                        res_str_full += f"\n\n[SYSTEM WARNING]: The user interrupted this action to give you a critical instruction: '{new_instruction}'. You MUST follow this instruction immediately."
                        
                # Truncate for the agent to prevent context window overflow (allow up to 4k chars)
                res_str_truncated = res_str_full
                if len(res_str_truncated) > 4000:
                    res_str_truncated = res_str_truncated[:4000] + "\n... [truncated for agent context]"
                
                url = "unknown"
                if hasattr(self, 'browser') and hasattr(self.browser, 'page') and self.browser.page:
                    url = self.browser.page.url
                
                # Log the FULL result to the log file (dual_print handles file+console)
                debug_info = (
                    f"[bold green]Tool Result:[/bold green] {res_str_full}\n\n"
                    f"[bold blue]--- DEBUG INFO ---[/bold blue]\n"
                    f"URL: {url}\n"
                    f"[bold blue]------------------[/bold blue]\n"
                )
                
                if hasattr(self, 'browser') and hasattr(self.browser, 'logger'):
                    self.browser.logger(debug_info)
                
                # Return the truncated result to the agent so it doesn't crash
                return res_str_truncated
            return wrapper

        # A list of method names
        methods = [
            report_result(self.browser_goto), report_result(self.browser_click), report_result(self.browser_click_xy),
            report_result(self.browser_click_text), report_result(self.browser_type), report_result(self.browser_scroll),
            report_result(self.browser_run_js), report_result(self.browser_extract_html), report_result(self.browser_get_interactables),
            report_result(self.browser_search_elements), report_result(self.browser_paste), report_result(self.load_skill),
            report_result(self.ask_user), report_result(self.finish_task), report_result(self.update_memory), 
            report_result(self.browser_request_visual), report_result(self.type_credential), report_result(self.browser_wait), 
            report_result(self.browser_wait_for_condition), report_result(self.browser_observe_changes),
            report_result(self.browser_switch_tab), report_result(self.browser_close_tab)
        ]
        if FunctionTool:
            return [FunctionTool(func=m) for m in methods]
        return methods
