"""Builds the ADK ``LlmAgent`` for one orchestrator/subagent instance.

Endpoint config is passed straight into ``LiteLlm`` — no more mutating global
``os.environ`` on every construction (which broke the moment two agents wanted
different endpoints).
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from ..session import AgentState, RunContext
from .prompts import build_system_prompt
from .tools import CodebotToolsRegistry


class CodebotAgent:
    def __init__(self, run_ctx: RunContext, depth: int = 0, role: str = "Main Orchestrator",
                 persona: str = "", invoke_subagent_callback=None):
        self.ctx = run_ctx
        self.config = run_ctx.config
        self.depth = depth
        self.role = role
        self.persona = persona
        self.invoke_subagent_callback = invoke_subagent_callback
        self.state = AgentState()

    async def build_instruction(self, task: str) -> str:
        skills_context = await self.ctx.memory.skills_context(task)
        # Only the root agent recalls cross-run lessons/episodes — subagents get a
        # tight, task-scoped brief already and injecting more would crowd their context.
        recalled = await self.ctx.memory.recall(task, self.depth) if self.depth == 0 else ""
        return build_system_prompt(
            depth=self.depth, role=self.role, persona=self.persona,
            max_depth=self.config.max_depth, skills_context=skills_context,
            scratchpad=self.state.scratchpad, task_list=self.state.task_list,
            recalled_memory=recalled,
        )

    async def create_adk_agent(self, task: str) -> LlmAgent:
        registry = CodebotToolsRegistry(self.ctx, self.state, self.depth, self.invoke_subagent_callback)
        tools = registry.get_tools_list()
        instruction = await self.build_instruction(task)
        model = LiteLlm(
            model=self.config.model,
            api_base=self.config.base_url,
            api_key=self.config.api_key,
            stream=True,
        )
        return LlmAgent(
            name=f"Codebot_{self.role.replace(' ', '')}",
            model=model,
            instruction=instruction,
            description=f"Autonomous browser agent. Role: {self.role}",
            tools=tools,
        )
