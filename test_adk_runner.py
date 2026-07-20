import asyncio
from google.adk.models.lite_llm import LiteLlm
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types

import os
os.environ["OPENAI_API_KEY"] = "ollama"

async def main():
    agent = LlmAgent(
        name="TestAgent",
        model=LiteLlm(model="openai/gemma4:31b", base_url="http://localhost:11434/v1", api_key="ollama", stream=True),
        instruction="Be helpful.",
        tools=[]
    )
    session_service = InMemorySessionService()
    try:
        session = await session_service.create_session(app_name="app", user_id="user", session_id="session")
    except TypeError:
        session = session_service.create_session(app_name="app", user_id="user", session_id="session")
    
    runner = Runner(agent=agent, app_name="app", session_service=session_service)
    
    content = types.Content(role="user", parts=[types.Part.from_text(text="make a 500 word poem")])
    
    async for event in runner.run_async(
        user_id="user", 
        session_id="session", 
        new_message=content,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE)
    ):
        if getattr(event, 'partial', False):
            if event.content and event.content.parts:
                for p in event.content.parts:
                    if hasattr(p, 'text') and p.text:
                        print(p.text, end="", flush=True)

asyncio.run(main())
