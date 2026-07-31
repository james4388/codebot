import datetime
import os
import asyncio
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from tools import CodebotToolsRegistry

class CodebotAgent:
    def __init__(self, browser_manager, skills_manager, base_url="http://localhost:11434", model_id="ollama/gemma4:31b", max_history_turns=8, log_file=None, logger=None, depth=0, role="Main Orchestrator", persona="", invoke_subagent_callback=None):
        self.browser = browser_manager
        self.skills = skills_manager
        self.base_url = base_url
        self.model_id = model_id
        self.max_history_turns = max_history_turns
        self.depth = depth
        self.role = role
        self.persona = persona
        self.invoke_subagent_callback = invoke_subagent_callback
        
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
        
        if self.depth == 0:
            task_list_str = "\nCURRENT CHECKLIST:\n(No tasks added yet. You MUST create a checklist.)\n"
            if 'task_list' in self.shared_state and self.shared_state['task_list']:
                task_list_str = "\nCURRENT CHECKLIST:\n"
                for i, t in enumerate(self.shared_state['task_list']):
                    mark = "[x]" if t["status"] == "completed" else "[ ]"
                    task_list_str += f"{i+1}. {mark} {t['task']}\n"

            role_directive = f"""You are the Main Orchestrator. 
Your job is to manage the browser UI and delegate heavy thinking to subagents.

CRITICAL PLAN-AND-EXECUTE INSTRUCTION: 
Before taking ANY actions, you MUST use the `manage_task_list` tool to create a high-level step-by-step plan for the entire objective. 
Use standardized, generalized task names (e.g., 'Authentication', 'Navigation', 'Data Extraction', 'Problem Solving') rather than overly specific ones. This ensures we can analyze metrics for these reusable tasks across different runs.
You must execute this checklist sequentially, using `manage_task_list` to mark items complete as you go.
{task_list_str}
For complex tasks (like algorithm solving or deep analysis), you MUST delegate to a subagent using the `invoke_subagent` tool. 
CRITICAL: DO NOT attempt to solve algorithmic problems yourself in your thoughts. Extract the problem text from the UI, and pass it directly to a subagent. 
When invoking a subagent, provide a short `role` (e.g. 'Leetcode Solver'), a detailed `persona`, and a strict `task` boundary. 
CRITICAL SUBAGENT OUTPUT INSTRUCTION: In your `task` prompt, you MUST explicitly specify the EXACT output format you need the subagent to return via `finish_task` (e.g., 'Return ONLY the complete, raw executable Python class Solution without markdown code blocks, explanations, or conversational filler so it can be pasted directly into the editor').
Example boundary: "Your task is ONLY to return the Python code solution. Do NOT attempt to use browser tools to submit it. I will handle the UI." 
For simple, one-off UI actions (clicking, typing, scrolling), perform them yourself."""
        else:
            role_directive = f"""You are a Subagent assigned to a specific task.
Your role is: {self.role}
Your persona: {self.persona}
CRITICAL: Focus ONLY on your assigned task. Do NOT attempt to solve the overall problem, and do NOT take UI actions (like submitting forms or navigating) unless explicitly requested in your task. 
Once your assigned task is complete, you MUST call `finish_task` immediately with your final output.
CRITICAL OUTPUT REQUIREMENT: When calling `finish_task(summary=...)`, your `summary` parameter MUST contain the EXACT output requested in your task (e.g., complete raw code without markdown blocks or conversational wrapper text). Do NOT omit details, use placeholders, or add conversational filler."""
            if self.depth < 3:
                role_directive += "\nIf your assigned task is too complex, you can delegate sub-tasks to your own subagents using the `invoke_subagent` tool."

        return f"""You are an autonomous browser agent with vision capabilities. Your goal is to accomplish the user's task.
{role_directive}

You will receive an image of the current browser screen and the current URL.
You must use the provided tools to interact with the browser. You can call multiple tools in one go if you are confident.
{memory_context}
{skills_context}

If a CLICK fails, try using browser_click_text, or ask the user for help.
CRITICAL CSS RULE: Do NOT use jQuery pseudo-classes like `:contains()`. They are invalid. If you need to click by text, use the `browser_click_text` tool, or use the Playwright-specific `:has-text('...')` selector. If you need to click an icon or an element without visible text, ALWAYS prioritize using `browser_search_elements` to search for it by keyword first. Only use `browser_get_interactables` as a last resort if you are completely lost, as it is very token-heavy and paginated.
You can also use browser_scroll to find hidden elements, or browser_run_js to execute custom Javascript.

DOM EXPLORATION RULE: NEVER use `browser_run_js` to dump massive arrays of elements or links from the page. This will instantly blow up your context window and crash the session. ALWAYS use `browser_search_elements` to find specific elements by keyword.

ANTI-LOOPING RULE: If an action fails twice, STOP and try a completely different approach. Do not repeat the exact same tool call with the same arguments. Do not get stuck in repetitive reasoning loops—make a decision and act immediately.
CODE ENTRY RULE: When entering large blocks of code into a web editor (like LeetCode), NEVER use the `browser_type` tool. Web editors auto-complete brackets and will completely break your formatting. ALWAYS use the `browser_paste` tool instead.
THINK BEFORE ACTING: You are encouraged to reason deeply, analyze screenshots carefully, and self-correct your assumptions (e.g., "Wait, looking at the screenshot...").
ANTI-YAPPING RULE: While reasoning is powerful, avoid falling into repetitive circular loops where you repeatedly say "Let's go!" or "Actually..." without ever making a tool call. Once you have reached a conclusion, STOP GENERATING TEXT and immediately output the tool call!

CRITICAL: You can call multiple tools in one go, but if you do, you MUST insert a `browser_wait` tool call between EVERY SINGLE action to allow the UI to catch up. Failure to wait between actions will break the browser. If your action causes a full page load (like clicking a login button), do not chain further actions. Take the action, finish your turn, and wait for the new screenshot to verify before continuing. If you chain tools and one of them fails, the rest of your chain will be automatically aborted.

E-LEARNING & CAROUSELS: If you are clicking 'Next' on a slide but the page is not progressing, the button might be visually disabled because you haven't completed the slide. Look for interactive elements on the slide itself (like arrows `< >`, tabs, play buttons, or bullet points) and click them first.

CRITICAL MEMORY INSTRUCTION: Your context window is limited, and you WILL forget things as the task progresses. You MUST proactively and frequently use the `update_memory` tool as a scratchpad! Use it to log your progress (e.g., "Completed step 2 of 5"), record what actions failed so you don't repeat them, and write down successful strategies for recurring problems so you can instantly reuse them instead of reinventing the wheel. Treat this as your persistent working memory!

CRITICAL SKILLS INSTRUCTION: Before you formulate your plan or take ANY actions for a new task, review the 'Available skills' list. If a skill seems relevant to the user's request, you MUST call the `load_skill` tool to read its detailed instructions FIRST. Do not guess how to solve a task if there is a skill for it.
"""

    async def create_adk_agent(self):
        tools_registry = CodebotToolsRegistry(self.browser, self.skills, self.shared_state, depth=self.depth, invoke_subagent_callback=self.invoke_subagent_callback)
        adk_tools = tools_registry.get_tools_list()
        
        system_instruction = await self.get_system_prompt()
        
        agent_name = f"CodebotBrowserAgent_{self.role.replace(' ', '')}"
        
        # Litellm integration via google.adk
        agent = LlmAgent(
            name=agent_name,
            model=LiteLlm(model=self.model_id, stream=True),
            instruction=system_instruction,
            description=f"Autonomous browser agent. Role: {self.role}",
            tools=adk_tools
        )
        return agent
