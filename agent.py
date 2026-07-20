import datetime
import os
import asyncio
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from tools import CodebotToolsRegistry

class CodebotAgent:
    def __init__(self, browser_manager, skills_manager, base_url="http://localhost:11434", model_id="ollama/gemma4:31b", max_history_turns=8, log_file=None, logger=None):
        self.browser = browser_manager
        self.skills = skills_manager
        self.base_url = base_url
        self.model_id = model_id
        
        # We need to tell LiteLLM about the base url. We can set it in the environment variable for LiteLLM.
        # Alternatively, we can pass it via LiteLlm constructor if supported. 
        # For safety, we set OPENAI_API_BASE and OPENAI_API_KEY environment variables which LiteLLM respects.
        os.environ["OPENAI_API_BASE"] = base_url
        os.environ["OPENAI_API_KEY"] = "ollama" # Dummy key for local Ollama
        
        self.shared_state = {
            'memory': "",
            'task_complete': False,
            'summary': "",
            'request_visual_next_turn': False
        }
        
        # Setup logging matching the old format
        self.log_file = log_file
        self.logger = logger

    async def get_system_prompt(self):
        skills_context = await self.skills.get_skills_context()
        memory_context = f"\nYOUR CURRENT TO-DO LIST/MEMORY:\n{self.shared_state['memory']}\n" if self.shared_state['memory'] else ""
        return f"""You are an autonomous browser agent with vision capabilities. Your goal is to accomplish the user's task.
You will receive an image of the current browser screen and the current URL.
You must use the provided tools to interact with the browser. You can call multiple tools in one go if you are confident.
{memory_context}
{skills_context}

If a CLICK fails, try using browser_click_text, or ask the user for help.
CRITICAL CSS RULE: Do NOT use jQuery pseudo-classes like `:contains()`. They are invalid. If you need to click by text, use the `browser_click_text` tool, or use the Playwright-specific `:has-text('...')` selector. If you need to click an icon or an element without visible text, ALWAYS prioritize using `browser_search_elements` to search for it by keyword first. Only use `browser_get_interactables` as a last resort if you are completely lost, as it is very token-heavy and paginated.
You can also use browser_scroll to find hidden elements, or browser_run_js to execute custom Javascript.

DOM EXPLORATION RULE: NEVER use `browser_run_js` to dump massive arrays of elements or links from the page. This will instantly blow up your context window and crash the session. ALWAYS use `browser_search_elements` to find specific elements by keyword.

ANTI-LOOPING RULE: If an action fails twice, STOP and try a completely different approach. Do not repeat the exact same tool call with the same arguments.
CODE ENTRY RULE: When entering large blocks of code into a web editor (like LeetCode), NEVER use the `browser_type` tool. Web editors auto-complete brackets and will completely break your formatting. ALWAYS use the `browser_paste` tool instead.
THINK BEFORE ACTING: Before you call any tools, always output a brief sentence explaining your logic and what you are trying to achieve.

CRITICAL: You can call multiple tools in one go, but if you do, you MUST insert a `browser_wait` tool call between EVERY SINGLE action to allow the UI to catch up. Failure to wait between actions will break the browser. If your action causes a full page load (like clicking a login button), do not chain further actions. Take the action, finish your turn, and wait for the new screenshot to verify before continuing. If you chain tools and one of them fails, the rest of your chain will be automatically aborted.

E-LEARNING & CAROUSELS: If you are clicking 'Next' on a slide but the page is not progressing, the button might be visually disabled because you haven't completed the slide. Look for interactive elements on the slide itself (like arrows `< >`, tabs, play buttons, or bullet points) and click them first.

CRITICAL MEMORY INSTRUCTION: Your context window is limited, and you WILL forget things as the task progresses. You MUST proactively and frequently use the `update_memory` tool as a scratchpad! Use it to log your progress (e.g., "Completed step 2 of 5"), record what actions failed so you don't repeat them, and write down successful strategies for recurring problems so you can instantly reuse them instead of reinventing the wheel. Treat this as your persistent working memory!

CRITICAL SKILLS INSTRUCTION: Before you formulate your plan or take ANY actions for a new task, review the 'Available skills' list. If a skill seems relevant to the user's request, you MUST call the `load_skill` tool to read its detailed instructions FIRST. Do not guess how to solve a task if there is a skill for it.
"""

    async def create_adk_agent(self):
        tools_registry = CodebotToolsRegistry(self.browser, self.skills, self.shared_state)
        adk_tools = tools_registry.get_tools_list()
        
        system_instruction = await self.get_system_prompt()
        
        # Litellm integration via google.adk
        agent = LlmAgent(
            name="CodebotBrowserAgent",
            model=LiteLlm(model=self.model_id, stream=True),
            instruction=system_instruction,
            description="Autonomous browser agent.",
            tools=adk_tools
        )
        return agent
