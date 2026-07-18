from skills_manager import SkillsManager
import json
import time
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Optional

class CodebotAgent:
    def __init__(self, browser_manager, skills_manager: SkillsManager, base_url="http://localhost:11434/v1", api_key="ollama", max_history_turns=8):
        import datetime
        import os
        self.browser = browser_manager
        self.skills = skills_manager
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.max_history_turns = max_history_turns
        self.history = []
        self.memory = ""
        
        self.browser.logger = self._log
        self.skills.logger = self._log
        
        # Setup logging
        session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"run_{session_id}.log")
        
        try:
            models = self.client.models.list()
            self.model_id = models.data[0].id if models.data else "local-model"
        except Exception as e:
            self._log(f"Warning: Could not fetch models: {e}")
            self.model_id = "local-model"
        
    def _log(self, text, console=True, end="\n"):
        if console:
            print(text, end=end, flush=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(str(text) + end)

    def get_system_prompt(self):
        skills_context = self.skills.get_skills_context()
        memory_context = f"\nYOUR CURRENT TO-DO LIST/MEMORY:\n{self.memory}\n" if self.memory else ""
        return f"""You are an autonomous browser agent with vision capabilities. Your goal is to accomplish the user's task.
You will receive an image of the current browser screen and the current URL.
You must use the provided tools to interact with the browser. You can call multiple tools in one go if you are confident.
{memory_context}
{skills_context}

If a CLICK fails, try using browser_click_text, or ask the user for help.
CRITICAL CSS RULE: Do NOT use jQuery pseudo-classes like `:contains()`. They are invalid. If you need to click by text, use the `browser_click_text` tool, or use the Playwright-specific `:has-text('...')` selector. If you need to click an icon or an element without visible text, use the `browser_get_interactables` tool to extract a list of all clickable elements and their valid CSS selectors.
You can also use browser_scroll to find hidden elements, or browser_run_js to execute custom Javascript.

CRITICAL: You can call multiple tools in one go, but if you do, you MUST insert a `browser_wait` tool call between EVERY SINGLE action to allow the UI to catch up. Failure to wait between actions will break the browser. If your action causes a full page load (like clicking a login button), do not chain further actions. Take the action, finish your turn, and wait for the new screenshot to verify before continuing. If you chain tools and one of them fails, the rest of your chain will be automatically aborted.

E-LEARNING & CAROUSELS: If you are clicking 'Next' on a slide but the page is not progressing, the button might be visually disabled because you haven't completed the slide. Look for interactive elements on the slide itself (like arrows `< >`, tabs, play buttons, or bullet points) and click them first.

CRITICAL MEMORY INSTRUCTION: If you discover a successful strategy for a recurring problem (e.g., a specific JS snippet that bypasses video timers), you MUST proactively use the `update_memory` tool to log it in your scratchpad. This ensures you can instantly reuse it on future slides or pages instead of reinventing the wheel!

CRITICAL SKILLS INSTRUCTION: Before you formulate your plan or take ANY actions for a new task, review the 'Available skills' list. If a skill seems relevant to the user's request, you MUST call the `load_skill` tool to read its detailed instructions FIRST. Do not guess how to solve a task if there is a skill for it.
"""

    def get_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "browser_goto",
                    "description": "Navigate to a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "The full URL to navigate to"}
                        },
                        "required": ["url"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_click",
                    "description": "Click an element by its CSS selector",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "selector": {"type": "string", "description": "A valid CSS selector"}
                        },
                        "required": ["selector"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_click_xy",
                    "description": "Click an exact (x, y) coordinate on the screen. Very useful for clicking elements that are hard to select with CSS, like captcha boxes or complex canvases.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number", "description": "The x-coordinate (horizontal)"},
                            "y": {"type": "number", "description": "The y-coordinate (vertical)"}
                        },
                        "required": ["x", "y"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_click_text",
                    "description": "Click an element by its visible text content",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "The visible text on the button or link"}
                        },
                        "required": ["text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_type",
                    "description": "Type text into an element found by CSS selector",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "selector": {"type": "string", "description": "CSS selector of the input field"},
                            "text": {"type": "string", "description": "The text to type"}
                        },
                        "required": ["selector", "text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_scroll",
                    "description": "Scroll the page up or down",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "direction": {"type": "string", "enum": ["up", "down"]},
                            "amount": {"type": "integer", "description": "Pixel amount to scroll, e.g. 500"}
                        },
                        "required": ["direction", "amount"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_run_js",
                    "description": "Run arbitrary Javascript in the page and get the stringified result. Very powerful.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "script": {"type": "string", "description": "Javascript code to evaluate"}
                        },
                        "required": ["script"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_extract_html",
                    "description": "Get the inner HTML of the first element matching the CSS selector",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "selector": {"type": "string", "description": "CSS selector of the element"}
                        },
                        "required": ["selector"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_get_interactables",
                    "description": "Extract a list of all interactive elements (buttons, links, inputs) currently visible on the page, including their CSS selectors, text, and aria-labels. Use this when you need to find the selector for an icon or element that lacks visible text.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_paste",
                    "description": "Paste a large block of text/code directly into an element. Bypasses auto-indentation issues found in code editors.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "selector": {"type": "string", "description": "CSS selector to click/focus before pasting"},
                            "text": {"type": "string", "description": "Text to paste"}
                        },
                        "required": ["selector", "text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "load_skill",
                    "description": "Load the detailed steps of a specific skill by its title.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "The exact title of the skill to load"}
                        },
                        "required": ["title"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask the user a question if you are stuck or need guidance",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "The question to ask the user"}
                        },
                        "required": ["question"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "finish_task",
                    "description": "Call this when the task is fully complete",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string", "description": "A summary of what was accomplished"}
                        },
                        "required": ["summary"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "update_memory",
                    "description": "Update your to-do list or memory. Use this to keep track of multi-step processes or important information you don't want to forget between steps.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "memory": {"type": "string", "description": "The new contents of your scratchpad memory. This will overwrite the old memory."}
                        },
                        "required": ["memory"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_request_visual",
                    "description": "Request a screenshot of the current page in the next turn. Use this if you are stuck and need visual confirmation of the layout.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "view_past_actions",
                    "description": "View a summary of your past actions and reasoning if they have been truncated from your memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "description": "How many past steps to retrieve (e.g. 10 or 20)."}
                        },
                        "required": ["limit"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "type_credential",
                    "description": "Securely types a credential (username or password). You can optionally provide a CSS selector to automatically find and focus the input field before typing. If you omit the selector, it types into the currently focused field.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "domain": {"type": "string", "description": "The domain name (e.g. 'leetcode.com')"},
                            "field": {"type": "string", "enum": ["username", "password"], "description": "Which credential to type"},
                            "selector": {"type": "string", "description": "Optional CSS selector for the input field"}
                        },
                        "required": ["domain", "field"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_wait",
                    "description": "Wait for a specified number of seconds to allow the page to load or animations to finish. Use this between chained actions if needed.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "seconds": {"type": "number", "description": "Number of seconds to wait (e.g., 1, 2.5)"}
                        },
                        "required": ["seconds"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_wait_for_condition",
                    "description": "Wait for an element to reach a specific state ('attached', 'detached', 'visible', 'hidden').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "selector": {"type": "string", "description": "CSS selector to wait for"},
                            "state": {"type": "string", "enum": ["attached", "detached", "visible", "hidden"], "description": "Desired state (default: visible)"},
                            "timeout": {"type": "integer", "description": "Timeout in milliseconds (default: 10000)"}
                        },
                        "required": ["selector"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_observe_changes",
                    "description": "Observe DOM text changes over a period of time, returning text that was added and removed. Useful for monitoring UI state transitions (e.g. Submitting -> Judging) without blowing up context window.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "timeout": {"type": "integer", "description": "Max timeout in milliseconds (default: 15000)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_switch_tab",
                    "description": "Switch to a different open tab by index",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "description": "The index of the tab to switch to"}
                        },
                        "required": ["index"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_close_tab",
                    "description": "Close the current tab or a specific tab by index",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "description": "Optional index of the tab to close. If omitted, closes the current tab."}
                        }
                    }
                }
            }
        ]

    def _handle_type_credential(self, domain, field, selector=None):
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
                            locators = self.browser.page.locator(selector).all()
                            focused = False
                            for loc in locators:
                                if loc.is_visible():
                                    loc.focus()
                                    focused = True
                                    break
                            if not focused:
                                return f"Failed: Could not find any visible element for selector {selector}"
                        except Exception as e:
                            return f"Failed: Could not focus selector {selector} - {e}"
                            
                    self.browser.unlock_user_input()
                    self.browser.page.keyboard.type(val, delay=50)
                    import time
                    time.sleep(0.5)
                    self.browser.lock_user_input()
                    return f"Successfully typed {field} securely (value hidden)."
                else:
                    return f"Failed: No {field} found for {domain} in {cred_file}."
        except Exception as e:
            return f"Error typing credential: {e}"

    def run(self, task_prompt):
        self._log(f"Starting task: {task_prompt}")
        self._log(f"Logging to: {self.log_file}")
        self._log(f"--- Session Started ---\nTask: {task_prompt}\n")
        
        self.history = [{"role": "user", "content": [{"type": "text", "text": f"Task: {task_prompt}"}]}]
        
        step_records = []
        user_assisted = False
        task_complete = False

        last_action_sig = None
        repeated_action_count = 0
        repeated_no_effect_count = 0
        last_b64_img = None
        consecutive_failures = 0
        consecutive_xy_clicks = 0
        
        request_visual_next_turn = False

        while not task_complete:
            # Observe
            self.browser.ensure_valid_page()
            self.browser.lock_user_input()
            try:
                self.browser.wait(2) # Wait for page to settle and popups to register
            except KeyboardInterrupt:
                self._log("\n[INTERRUPT] Flow paused by user (Ctrl+C).")
                self.browser.unlock_user_input()
                user_input = input("\n[MANUAL OVERRIDE] Enter guidance for the agent (or type 'exit' to quit): ")
                if user_input.lower().strip() == 'exit':
                    self._log("Exiting by user request...")
                    break
                if user_input.strip():
                    self.history.append({"role": "user", "content": [{"type": "text", "text": f"SYSTEM WARNING: The user interrupted you and said: {user_input}"}]})
                self.browser.lock_user_input()
                continue
            
            
            if request_visual_next_turn:
                b64_img = self.browser.get_screenshot_base64()
                visual_change = (b64_img != last_b64_img) if last_b64_img is not None else True
                last_b64_img = b64_img
            else:
                b64_img = None
                visual_change = False
            
            dom_hash = self.browser.get_dom_state_hash()
            dom_change = (dom_hash != getattr(self, 'last_dom_hash', None)) if getattr(self, 'last_dom_hash', None) is not None else True
            self.last_dom_hash = dom_hash
            
            # Compute DOM Diff for prompt
            current_interactables = self.browser.get_interactables() or []
            current_elements = {f"{e.get('selector', '')} ({e.get('text', '')})" for e in current_interactables}
            last_elements = getattr(self, 'last_interactables_set', current_elements)
            added_elements = current_elements - last_elements
            removed_elements = last_elements - current_elements
            self.last_interactables_set = current_elements
            
            dom_diff_str = ""
            if added_elements or removed_elements:
                dom_diff_str = "\nDOM Diff Since Last Action:"
                if added_elements:
                    dom_diff_str += f"\n  Added: {', '.join(list(added_elements)[:5])}"
                if removed_elements:
                    dom_diff_str += f"\n  Removed: {', '.join(list(removed_elements)[:5])}"
            
            current_url = self.browser.get_url()
            
            # Catch NTLM / SSO popups which crash the page content
            if current_url.startswith("chrome-error://"):
                self._log(f"[ANTI-LOOP] Network error or Auth popup detected ({current_url}).")
                self.browser.unlock_user_input()
                user_input = input(f"\n[MANUAL OVERRIDE] Network error or SSO Auth Popup detected. Please complete the login on the screen, then press Enter to continue: ")
                self.history.append({"role": "user", "content": [{"type": "text", "text": f"The page failed to load (possibly due to an SSO popup). The user intervened manually: {user_input}"}]})
                self.browser.lock_user_input()
                # Refresh observation after user fixes it
                current_url = self.browser.get_url()
                b64_img = self.browser.get_screenshot_base64()
            
            viewport = self.browser.page.viewport_size
            width = viewport["width"] if viewport else 1920
            height = viewport["height"] if viewport else 1080
            
            tabs_info = self.browser.get_tabs_info()
            
            self._log(f"\n--- DEBUG INFO ---")
            self._log(f"URL: {current_url}")
            if self.memory:
                self._log(f"Memory (Scratchpad):\n{self.memory}")
            self._log(f"Consecutive Failures: {consecutive_failures} | Repeated Actions: {repeated_action_count} | Visual Change: {visual_change} | DOM Change: {dom_change}")
            self._log(f"------------------\n")
            
            history_to_keep = self.history[1:] if len(self.history) > 1 else []
            max_messages = self.max_history_turns * 2
            if len(history_to_keep) > max_messages:
                slice_idx = len(history_to_keep) - max_messages
                # Ensure we don't sever a tool call from its result
                if slice_idx < len(history_to_keep):
                    msg = history_to_keep[slice_idx]
                    role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
                    if role == "tool":
                        slice_idx -= 1
                recent_history = history_to_keep[slice_idx:]
            else:
                recent_history = history_to_keep

            messages = [
                {"role": "system", "content": self.get_system_prompt()},
                self.history[0]
            ] + recent_history
            
            user_content = [{"type": "text", "text": f"Current URL: {current_url}\nViewport size: {width}x{height}\nDOM Changed Since Last Action: {dom_change}{dom_diff_str}\n\nOpen Tabs:\n{tabs_info}\n\nBased on the screen, use a tool to take the next action."}]
            
            if request_visual_next_turn and b64_img:
                user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
                request_visual_next_turn = False
                
            messages.append({"role": "user", "content": user_content})

            self._log("\nThinking...")
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    tools=self.get_tools(),
                    tool_choice="auto",
                    temperature=0.6,
                    frequency_penalty=0.5,
                    max_tokens=4096,
                    extra_body={"think": True}
                )
                
                response_msg = response.choices[0].message
                
                # We need to append the model's message exactly as is to keep history valid
                self.history.append(response_msg)
                
                # Extract reasoning content for models like DeepSeek/Gemma reasoning
                reasoning = getattr(response_msg, 'reasoning_content', None) or getattr(response_msg, 'reasoning', None)
                if not reasoning and hasattr(response_msg, 'model_extra') and response_msg.model_extra:
                    reasoning = response_msg.model_extra.get('reasoning_content', '') or response_msg.model_extra.get('thinking', '')
                
                content = response_msg.content or ""
                
                # Also try to extract <think> tags manually if they leaked into content
                if not reasoning and "<think>" in content and "</think>" in content:
                    import re
                    match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
                    if match:
                        reasoning = match.group(1).strip()
                        content = content.replace(match.group(0), "").strip()
                        
                output_text = content
                if reasoning:
                    output_text = f"[Reasoning]\n{reasoning}\n\n[Content]\n{content}"
                    
                if output_text.strip():
                    self._log(f"\n--- Agent Response ---\n{output_text.strip()}\n----------------------\n")
                    
                if response.choices[0].finish_reason == "length":
                    warning_msg = "\n⚠️ [WARNING]: The agent hit the max_tokens limit and was cut off mid-thought! It did not finish generating its response or tool calls."
                    self._log(warning_msg)
                
                if response_msg.tool_calls:
                    abort_chain = False
                    for tool_call in response_msg.tool_calls:
                        func_name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)
                        
                        self._log(f"Tool Call: {func_name} | Args: {args}")
                        
                        step_records.append({"action": func_name, "args": args})
                        tool_result_str = ""
                        
                        if abort_chain:
                            tool_result_str = "Failed: Aborted because a previous tool in this chained sequence failed."
                        elif func_name == "browser_goto":
                            self.browser.lock_user_input(f"🤖 Navigating to {args.get('url')}...")
                            success, msg = self.browser.go_to(args.get("url"))
                            if success:
                                tool_result_str = "Successfully navigated."
                            else:
                                if "Timeout" in msg:
                                    self._log(f"[ANTI-LOOP] Navigation timed out. Possible SSO/Auth popup.")
                                    self.browser.unlock_user_input()
                                    user_input = input(f"\n[MANUAL OVERRIDE] Navigation timed out (possible SSO popup). Complete any manual tasks and press Enter to continue: ")
                                    self.history.append({"role": "user", "content": [{"type": "text", "text": f"Navigation timed out. The user intervened: {user_input}"}]})
                                    self.browser.lock_user_input()
                                    tool_result_str = "Navigation timed out, but user manually intervened and fixed it."
                                else:
                                    tool_result_str = f"Failed: {msg}"
                        elif func_name == "browser_click":
                            self.browser.lock_user_input(f"🤖 Clicking element...")
                            success, msg = self.browser.smooth_click(args.get("selector"))
                            tool_result_str = "Click succeeded." if success else f"Failed: {msg}"
                        elif func_name == "browser_click_xy":
                            x = float(args.get("x"))
                            y = float(args.get("y"))
                            self.browser.lock_user_input(f"🤖 Clicking exact coordinate ({x}, {y})...")
                            success, msg = self.browser.smooth_click_xy(x, y)
                            tool_result_str = f"Clicked coordinate ({x}, {y})."
                        elif func_name == "browser_click_text":
                            self.browser.lock_user_input(f"🤖 Clicking text '{args.get('text')}'...")
                            success, msg = self.browser.smooth_click_text(args.get("text"))
                            tool_result_str = "Click succeeded." if success else f"Failed: {msg}"
                        elif func_name == "browser_type":
                            self.browser.lock_user_input(f"🤖 Typing text...")
                            success = self.browser.smooth_type(args.get("selector"), args.get("text"))
                            tool_result_str = "Type succeeded." if success else "Failed to find element to type."
                        elif func_name == "browser_paste":
                            self.browser.lock_user_input(f"🤖 Pasting code block...")
                            success = self.browser.smooth_paste(args.get("selector"), args.get("text"))
                            tool_result_str = "Paste succeeded." if success else "Failed to find element to paste into."
                        elif func_name == "browser_scroll":
                            self.browser.lock_user_input(f"🤖 Scrolling...")
                            success = self.browser.scroll(args.get("direction"), args.get("amount"))
                            tool_result_str = "Scroll succeeded." if success else "Failed to scroll."
                        elif func_name == "browser_run_js":
                            self.browser.lock_user_input(f"🤖 Executing script...")
                            res = self.browser.run_js(args.get("script"))
                            tool_result_str = f"JS Result: {res}"
                        elif func_name == "load_skill":
                            self.browser.lock_user_input(f"🤖 Loading skill '{args.get('title')}'...")
                            res = self.skills.get_skill_details(args.get("title"))
                            tool_result_str = f"Skill Steps:\n{res}"
                        elif func_name == "browser_get_interactables":
                            self.browser.lock_user_input("🤖 Extracting interactable elements...")
                            elements = self.browser.get_interactables()
                            if elements:
                                tool_result_str = f"Found {len(elements)} interactable elements:\n" + json.dumps(elements, indent=2)
                            else:
                                tool_result_str = "No interactable elements found or error occurred."
                        elif func_name == "browser_extract_html":
                            self.browser.lock_user_input(f"🤖 Extracting HTML...")
                            res = self.browser.extract_html(args.get("selector"))
                            tool_result_str = f"HTML: {res}"
                        elif func_name == "browser_request_visual":
                            request_visual_next_turn = True
                            tool_result_str = "Visual screenshot will be provided in the next turn."
                        elif func_name == "ask_user":
                            self.browser.unlock_user_input()
                            self._log(f"\n[AGENT NEEDS HELP]: {args.get('question')}")
                            user_input = input("Your guidance: ")
                            user_assisted = True
                            tool_result_str = f"User responded: {user_input}"
                            self.browser.lock_user_input()
                        elif func_name == "finish_task":
                            self.browser.lock_user_input("🤖 Task Complete!")
                            self._log(f"\nTask Complete! Summary: {args.get('summary')}")
                            task_complete = True
                            tool_result_str = "Task marked as complete."
                        elif func_name == "update_memory":
                            self.memory = args.get("memory", "")
                            self.browser.lock_user_input("🤖 Updating memory...")
                            tool_result_str = f"Memory updated to: {self.memory}"
                        elif func_name == "view_past_actions":
                            limit = int(args.get("limit", 10))
                            past = step_records[-limit:] if limit > 0 else step_records
                            self.browser.lock_user_input(f"🤖 Retrieving last {limit} actions...")
                            if not past:
                                tool_result_str = "No past actions available."
                            else:
                                tool_result_str = "Past Actions:\n" + "\n".join([f"- {s['action']}({s['args']})" for s in past])
                        elif func_name == "type_credential":
                            self.browser.lock_user_input(f"🤖 Typing {args.get('field')}...")
                            domain = args.get("domain", "")
                            if "://" in domain:
                                domain = domain.split("://")[1]
                            domain = domain.split("/")[0].split(":")[0]
                            field = args.get("field")
                            selector = args.get("selector")
                            tool_result_str = self._handle_type_credential(domain, field, selector)
                        elif func_name == "browser_wait":
                            seconds = float(args.get("seconds", 1.0))
                            self.browser.lock_user_input(f"🤖 Waiting for {seconds}s...")
                            time.sleep(seconds)
                            tool_result_str = f"Waited {seconds} seconds."
                        elif func_name == "browser_wait_for_condition":
                            selector = args.get("selector")
                            state = args.get("state", "visible")
                            timeout = int(args.get("timeout", 10000))
                            self.browser.lock_user_input(f"🤖 Waiting for {selector} to be {state}...")
                            success, msg = self.browser.wait_for_condition(selector, state, timeout)
                            if success:
                                tool_result_str = f"Element {selector} reached state {state}."
                            else:
                                tool_result_str = f"Failed to wait for {selector} to reach {state}. Reason: {msg}"
                        elif func_name == "browser_observe_changes":
                            timeout = int(args.get("timeout", 15000))
                            self.browser.lock_user_input("🤖 Observing DOM changes...")
                            diff = self.browser.observe_changes(timeout)
                            tool_result_str = f"DOM Text Changes: {json.dumps(diff)}"
                        elif func_name == "browser_switch_tab":
                            index = int(args.get("index", 0))
                            self.browser.lock_user_input(f"🤖 Switching to tab {index}...")
                            success = self.browser.switch_tab(index)
                            tool_result_str = "Switched tab." if success else "Failed to switch tab."
                        elif func_name == "browser_close_tab":
                            index = args.get("index")
                            index = int(index) if index is not None else None
                            self.browser.lock_user_input(f"🤖 Closing tab {index if index is not None else 'current'}...")
                            success = self.browser.close_tab(index)
                            tool_result_str = "Closed tab." if success else "Failed to close tab."
                        else:
                            self.browser.lock_user_input("🤖 Processing...")
                            tool_result_str = "Unknown tool."
                            
                        self._log(f"Tool Result: {tool_result_str}\n")
                        self.history.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result_str
                        })

                        # Anti-looping logic
                        action_sig = f"{func_name}({args})"
                        if "Failed" in tool_result_str:
                            abort_chain = True
                            consecutive_failures += 1
                        else:
                            consecutive_failures = 0
                            
                        if func_name == "browser_click_xy":
                            consecutive_xy_clicks += 1
                        else:
                            consecutive_xy_clicks = 0
                            
                        if action_sig == last_action_sig:
                            repeated_action_count += 1
                            if not visual_change and not dom_change:
                                repeated_no_effect_count += 1
                            else:
                                repeated_no_effect_count = 0
                        else:
                            last_action_sig = action_sig
                            repeated_action_count = 1
                            repeated_no_effect_count = 0
                            
                        # Handle consecutive failures across DIFFERENT actions (e.g. selector roulette)
                        if consecutive_failures == 3:
                            self._log(f"[ANTI-LOOP] Injecting system warning for 3 consecutive failures")
                            self.history.append({"role": "system", "content": [{"type": "text", "text": "SYSTEM WARNING: You have failed 3 actions in a row. Stop blindly guessing selectors. Use `browser_run_js` to inspect the DOM, or use the `ask_user` tool for help."}]})
                        elif consecutive_failures >= 5:
                            self._log(f"[ANTI-LOOP] Agent is stuck failing. Forcing manual override.")
                            self.browser.unlock_user_input()
                            user_input = input(f"\n[MANUAL OVERRIDE] Agent failed 5 times in a row. Provide guidance: ")
                            self.history.append({"role": "user", "content": [{"type": "text", "text": user_input}]})
                            self.browser.lock_user_input()
                            consecutive_failures = 0
                            repeated_action_count = 0
                            
                        # Handle coordinate roulette
                        elif consecutive_xy_clicks == 3:
                            self._log(f"[ANTI-LOOP] Injecting system warning for coordinate roulette")
                            self.history.append({"role": "system", "content": [{"type": "text", "text": "SYSTEM WARNING: You have guessed X,Y coordinates 3 times in a row. If the page is not progressing, you are missing the target. Stop guessing coordinates! Use the `browser_get_interactables` tool to extract a list of all clickable elements and their valid CSS selectors, then use `browser_click`."}]})
                        elif consecutive_xy_clicks >= 5:
                            self._log(f"[ANTI-LOOP] Agent is stuck guessing coordinates. Forcing manual override.")
                            self.browser.unlock_user_input()
                            user_input = input(f"\n[MANUAL OVERRIDE] Agent is stuck guessing coordinates. Provide guidance: ")
                            self.history.append({"role": "user", "content": [{"type": "text", "text": user_input}]})
                            self.browser.lock_user_input()
                            consecutive_xy_clicks = 0
                            repeated_action_count = 0
                            
                        # Handle repeated exact actions that are succeeding but going nowhere visually
                        elif "Failed" not in tool_result_str:
                            if repeated_no_effect_count == 3:
                                self._log(f"[ANTI-LOOP] Injecting system warning for 3 repeats with NO visual effect")
                                self.history.append({"role": "system", "content": [{"type": "text", "text": "SYSTEM WARNING: You have repeated this exact action 3 times, and the screen has not changed at all. The button is either disabled, or you need to interact with a different element."}]})
                            elif repeated_no_effect_count >= 5:
                                self._log(f"[ANTI-LOOP] Agent is stuck on dead element. Forcing manual override.")
                                self.browser.unlock_user_input()
                                user_input = input(f"\n[MANUAL OVERRIDE] Agent is repeatedly clicking a dead element. Provide guidance: ")
                                self.history.append({"role": "user", "content": [{"type": "text", "text": user_input}]})
                                self.browser.lock_user_input()
                                repeated_no_effect_count = 0
                                repeated_action_count = 0
                                
                            # Absolute fallback for infinite paginations (e.g. 30 times even WITH visual changes)
                            elif repeated_action_count == 25:
                                self._log(f"[ANTI-LOOP] Agent has repeated action 25 times. Pausing.")
                                self.browser.unlock_user_input()
                                user_input = input(f"\n[MANUAL OVERRIDE] Agent has repeated this action 25 times (with visual progress). Press Enter to let it continue, or provide guidance: ")
                                if user_input.strip():
                                    self.history.append({"role": "user", "content": [{"type": "text", "text": user_input}]})
                                self.browser.lock_user_input()
                                repeated_action_count = 0
                else:
                    self._log("No tool calls were made by the agent. It might be talking to you.")
                    self.browser.unlock_user_input()
                    user_input = input("\n[MANUAL OVERRIDE] Your response (or press Enter to continue): ")
                    if user_input.strip():
                        self.history.append({"role": "user", "content": [{"type": "text", "text": user_input}]})
                    self.browser.lock_user_input()
                    
            except KeyboardInterrupt:
                self._log("\n[INTERRUPT] Flow paused by user (Ctrl+C).")
                self.browser.unlock_user_input()
                user_input = input("\n[MANUAL OVERRIDE] Enter guidance for the agent (or type 'exit' to quit): ")
                if user_input.lower().strip() == 'exit':
                    self._log("Exiting by user request...")
                    break
                if user_input.strip():
                    self.history.append({"role": "user", "content": [{"type": "text", "text": f"SYSTEM WARNING: The user interrupted you and said: {user_input}"}]})
                self.browser.lock_user_input()
            except Exception as e:
                self._log(f"LLM Error: {e}")
                time.sleep(5)

        # After DONE, reconcile and save skill
        self._log("\nReconciling skill...")
        self.browser.unlock_user_input()
        
        # Truncate step records if they contain massive scripts
        for step in step_records:
            if step['action'] == 'browser_run_js' and len(str(step['args'])) > 100:
                step['args']['script'] = '<truncated script>'
                
        summary_prompt = f"""You are creating a reusable skill macro based on a specific execution trace.
Look at the following execution steps. Generalize the specific task into a broader skill.
For example, if the steps solve LeetCode problem 3532, the skill should be 'solve_leetcode_daily_problem'.
Return a JSON object with EXACTLY these keys:
- 'title': A short, generalized snake_case title.
- 'description': A detailed description of the pattern so future agents know how to apply it.
- 'generalized_steps': A list of tool call objects in the exact format {{"action": "...", "args": {{...}}}}. Keep the tool structures but generalize the string values inside the args (e.g. use "Target problem name" instead of "3532. Path Existence..."). Do NOT output plain strings, they MUST be JSON objects matching the tool schemas.
Raw Steps: {json.dumps(step_records)}
"""
        try:
            res = self.client.chat.completions.create(
                model="local-model",
                messages=[{"role": "user", "content": summary_prompt}],
                temperature=0.1
            )
            # Try parsing JSON safely
            import re
            match = re.search(r'\{.*?\}', res.choices[0].message.content, re.DOTALL)
            if match:
                summary_data = json.loads(match.group(0))
            else:
                summary_data = {}
                
            title = summary_data.get("title", f"skill_{int(time.time())}")
            desc = summary_data.get("description", "Auto-generated description.")
            generic_steps = summary_data.get("generalized_steps", step_records)
            
            path = self.skills.save_skill(title, desc, generic_steps)
            self._log(f"Saved new generalized skill to {path}")
        except Exception as e:
            self._log(f"Could not generate skill summary: {e}")
            self.skills.save_skill(f"Skill_{int(time.time())}", "Saved skill", step_records)
