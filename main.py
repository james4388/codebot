import argparse
import asyncio
from rich.console import Console
from rich.panel import Panel
from rich.live import Live
from rich.text import Text
from rich.markdown import Markdown
from google.adk.agents.run_config import RunConfig, StreamingMode
import json
import datetime
import os
import signal
import sys

interrupted = False
global_shared_state = None

def sigint_handler(signum, frame):
    global interrupted
    
    if global_shared_state is not None:
        if global_shared_state.get('interrupted'):
            dual_print("\n[bold red]Forced exit.[/bold red]")
            import sys
            sys.exit(1)
        global_shared_state['interrupted'] = True
    else:
        if interrupted:
            dual_print("\n[bold red]Forced exit.[/bold red]")
            import sys
            sys.exit(1)
        interrupted = True
        
    dual_print("\n[bold yellow]Agent paused. Waiting for current operation to yield...[/bold yellow]")

from browser import BrowserManager
from skills_manager import SkillsManager
from agent import CodebotAgent

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

console = Console()

session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs("logs", exist_ok=True)
LOG_FILE = os.path.join("logs", f"run_{session_id}.log")

def dual_print(*args, **kwargs):
    console.print(*args, **kwargs)
    text = args[0] if args else ""
    if isinstance(text, str):
        try:
            clean_text = Text.from_markup(text).plain
        except Exception:
            clean_text = str(text)
    else:
        clean_text = str(text)
    end = kwargs.get('end', '\n')
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(clean_text + end)

def dual_input(prompt_text):
    user_input = console.input(prompt_text)
    try:
        clean_prompt = Text.from_markup(prompt_text).plain
    except Exception:
        clean_prompt = prompt_text
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(clean_prompt + user_input + "\n")
    return user_input

async def run_agent_loop(codebot_mgr, prompt):
    global interrupted
    adk_agent = await codebot_mgr.create_adk_agent()
    
    session_service = InMemorySessionService()
    # InMemorySessionService might have create_session async, or sync based on adk internals.
    # From ADK docs: asyncio.run(session_service.create_session(...)) or await session_service.create_session(...)
    app_name = "codebot_app"
    user_id = "cli_user"
    session_id = "cli_session"
    
    try:
        session = await session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    except TypeError:
        # Some versions might be sync
        session = session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
        
    runner = Runner(agent=adk_agent, app_name=app_name, session_service=session_service)
    
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    
    dual_print("[bold cyan]Agent is thinking...[/bold cyan]")
    
    # We loop until task is complete.
    # We loop until task is complete.
    while not codebot_mgr.shared_state['task_complete']:
        try:
            async for event in runner.run_async(
                user_id=user_id, 
                session_id=session_id, 
                new_message=content,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE)
            ):
                # Process streaming events
                if getattr(event, 'partial', False):
                    # Partial chunk: print to console in real-time, but don't log yet
                    if hasattr(event, 'reasoning') and event.reasoning:
                        print(f"[dim][Thinking]: {event.reasoning}[/dim]", end="", flush=True)
                    if getattr(event, 'content', None) and getattr(event.content, 'parts', None):
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                print(part.text, end="", flush=True)
                else:
                    # Final chunk: log the complete text to file (since we already streamed to console)
                    if getattr(event, 'content', None) and getattr(event.content, 'parts', None):
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                with open(LOG_FILE, "a", encoding="utf-8") as f:
                                    f.write(part.text)
                            # Tool calls are only resolved in the final chunk
                            if hasattr(part, 'function_call') and part.function_call:
                                call_str = f"\n[TOOL CALL] {part.function_call.name}({part.function_call.args})\n"
                                dual_print(f"[bold magenta]{call_str}[/bold magenta]", end="")
            
            dual_print("") # newline after streaming
            
            if codebot_mgr.shared_state['task_complete']:
                dual_print(f"[bold green]Task Finished: {codebot_mgr.shared_state['summary']}[/bold green]")
                break
                
            if codebot_mgr.shared_state['request_visual_next_turn']:
                codebot_mgr.shared_state['request_visual_next_turn'] = False
                b64 = await codebot_mgr.browser.get_screenshot_base64()
                # Feed visual back to agent
                content = types.Content(role="user", parts=[
                    types.Part.from_text(text="Here is the requested screenshot of the current page."),
                    # Depending on exact vision syntax for google.genai, might need from_bytes or similar, but text fallback is here.
                ])
                continue
                
            # If agent didn't finish but stopped, we might need to prompt it to continue.
            content = types.Content(role="user", parts=[types.Part.from_text(text="Please continue or call finish_task.")])

        except asyncio.exceptions.CancelledError:
            # Re-raise if the event loop is actually shutting down
            raise
        except Exception as e:
            dual_print(f"[bold red]Error during agent run: {e}[/bold red]")
            break

async def main_async():
    parser = argparse.ArgumentParser(description="Codebot CLI Agent")
    parser.add_argument("--prompt", type=str, help="The task you want the agent to accomplish")
    parser.add_argument("--url", type=str, default="http://localhost:11434/v1", help="Ollama API URL")
    parser.add_argument("--model", type=str, default="openai/gemma4:31b", help="LiteLLM Model ID")
    args = parser.parse_args()

    dual_print(Panel.fit("[bold green]Welcome to Codebot CLI Agent[/bold green]"))

    prompt = args.prompt
    if not prompt:
        prompt = dual_input("[bold cyan]Enter your prompt:[/bold cyan] ")

    dual_print(f"[bold yellow]Initializing skills and browser...[/bold yellow]")
    
    skills_manager = SkillsManager(logger=dual_print)
    browser_manager = BrowserManager(logger=dual_print)
    
    global global_shared_state
    
    agent_mgr = None
    try:
        await browser_manager.start()
        
        agent_mgr = CodebotAgent(
            browser_manager=browser_manager,
            skills_manager=skills_manager,
            base_url=args.url,
            model_id=args.model,
            log_file=LOG_FILE,
            logger=dual_print
        )
        
        global_shared_state = agent_mgr.shared_state
        
        await run_agent_loop(agent_mgr, prompt)
    except KeyboardInterrupt:
        dual_print("[bold red]\nProcess interrupted by user.[/bold red]")
    finally:
        dual_print("[bold yellow]Cleaning up...[/bold yellow]")
        await browser_manager.close()
        if agent_mgr:
            dual_print(f"[bold cyan]Session log saved to: {LOG_FILE}[/bold cyan]")
        dual_print("[bold green]Done.[/bold green]")

def main():
    signal.signal(signal.SIGINT, sigint_handler)
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
