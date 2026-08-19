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

def is_gibberish_or_loop(text: str) -> tuple[bool, str]:
    """
    Detects if an LLM has degenerated into autoregressive gibberish, letter salad, 
    punctuation floods, or repetitive chanting loops without penalizing legitimate long reasoning.
    """
    import re
    from collections import Counter
    
    # 1. Punctuation / Symbol Flood (e.g. "GOGOGO!!!!!!!!!!", ")))))))))", "???????")
    flood_match = re.search(r'([!?)(\]\/\\~|]){8,}', text)
    if flood_match:
        return True, f"Punctuation flood detected ('{flood_match.group(0)[:8]}...')"
        
    words = text.split()
    total_words = len(words)
    if total_words < 30:
        return False, ""
        
    # 2. Letter Salad / BPE Token Degeneration (e.g. "l A l d o n e L P B U S O N EC v r i p")
    single_char_words = sum(1 for w in words if len(w) == 1 and w.isalpha())
    if total_words >= 50 and (single_char_words / total_words) > 0.30:
        return True, f"Letter-salad gibberish detected ({int((single_char_words/total_words)*100)}% single-character words)"
        
    # 3. Chanting / Phrase Repetition (N-gram loop, e.g. "a la carte" repeated 15+ times making up >5% of text)
    words_clean = [w.lower() for w in re.findall(r'\b[a-zA-Z]{2,}\b', text)]
    if len(words_clean) >= 30:
        trigrams = [tuple(words_clean[i:i+3]) for i in range(len(words_clean)-2)]
        counts = Counter(trigrams)
        if counts:
            most_common_trigram, max_count = counts.most_common(1)[0]
            if max_count >= 15 and (max_count / len(trigrams)) > 0.05:
                phrase = " ".join(most_common_trigram)
                return True, f"Repetitive chanting loop detected ('{phrase}' repeated {max_count} times)"
                
        # 4. Single-word chanting (e.g. "gogogo" or "done" repeated 20+ times making up >10% of text)
        word_counts = Counter(words_clean)
        for w, count in word_counts.items():
            if len(w) >= 5 and count >= 20 and (count / len(words_clean)) > 0.10:
                return True, f"Word chanting loop detected ('{w}' repeated {count} times)"
                
    return False, ""

async def execute_agent(codebot_mgr, prompt, user_id, adk_session_id, max_turns=None):
    global interrupted
    from metrics_logger import MetricsLogger
    metrics_logger = MetricsLogger(adk_session_id)
    codebot_mgr.shared_state['metrics_logger'] = metrics_logger
    
    adk_agent = await codebot_mgr.create_adk_agent()
    
    session_service = InMemorySessionService()
    app_name = "codebot_app"
    
    try:
        session = await session_service.create_session(app_name=app_name, user_id=user_id, session_id=adk_session_id)
    except TypeError:
        # Some versions might be sync
        session = session_service.create_session(app_name=app_name, user_id=user_id, session_id=adk_session_id)
        
    runner = Runner(agent=adk_agent, app_name=app_name, session_service=session_service)
    
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    
    agent_prefix = f"[{codebot_mgr.role}({codebot_mgr.depth})]"
    
    dual_print(f"[bold cyan]{agent_prefix} is thinking...[/bold cyan]")
    
    turns_taken = 0
    full_generated_text = ""
    
    # We loop until task is complete.
    while not codebot_mgr.shared_state['task_complete']:
        if interrupted or codebot_mgr.shared_state.get('interrupted'):
            dual_print(f"\n[bold red]{agent_prefix} Execution interrupted by user.[/bold red]")
            return "Execution interrupted by user."
            
        if max_turns and turns_taken >= max_turns:
            return f"Failed: Subagent exceeded max turns ({max_turns})."
            
        turns_taken += 1
        codebot_mgr.shared_state['abort_chain'] = False
        
        try:
            from google.adk.sessions.base_session_service import GetSessionConfig

            turn_text = ""
            runaway_turn = False
            runaway_reason = ""
            llm_turn_active = False
            async for event in runner.run_async(
                user_id=user_id, 
                session_id=adk_session_id, 
                new_message=content,
                run_config=RunConfig(
                    streaming_mode=StreamingMode.SSE,
                    get_session_config=GetSessionConfig(num_recent_events=codebot_mgr.max_history_turns * 2)
                )
            ):
                if interrupted or codebot_mgr.shared_state.get('interrupted'):
                    dual_print(f"\n[bold red]{agent_prefix} Execution interrupted by user.[/bold red]")
                    return "Execution interrupted by user."

                # Process streaming events
                if not llm_turn_active:
                    codebot_mgr.shared_state['abort_chain'] = False
                    llm_turn_active = True

                if hasattr(event, 'reasoning') and event.reasoning:
                    print(f"[dim]{agent_prefix} [Thinking]: {event.reasoning}[/dim]", end="", flush=True)
                
                if getattr(event, 'content', None) and getattr(event.content, 'parts', None):
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            print(part.text, end="", flush=True)
                            turn_text += part.text
                            full_generated_text += part.text
                            if len(turn_text) > 200:
                                is_gib, gib_reason = is_gibberish_or_loop(turn_text)
                                if is_gib:
                                    dual_print(f"\\n\\n[bold red][SYSTEM HARNESS INTERVENTION]: Degenerate AI output detected ({gib_reason}). Aborting stream to prevent context corruption.[/bold red]")
                                    runaway_turn = True
                                    runaway_reason = gib_reason
                                    break
                        # Tool calls are only resolved in the final chunk
                        if hasattr(part, 'function_call') and part.function_call:
                            from rich.markup import escape
                            escaped_args = escape(str(part.function_call.args))
                            call_str = f"\n{agent_prefix} [TOOL CALL] {part.function_call.name}({escaped_args})\n"
                            dual_print(f"[bold magenta]{call_str}[/bold magenta]", end="")
                            metrics_logger.tool_calls += 1
                            metrics_logger.log_event("tool_call", {
                                "name": part.function_call.name,
                                "args": str(part.function_call.args)
                            })
                    if runaway_turn:
                        break
                            
                if getattr(event, 'usage_metadata', None):
                    llm_turn_active = False
                    tokens = getattr(event.usage_metadata, 'candidates_token_count', 0) or event.usage_metadata.total_token_count
                    dual_print(f"\n[dim cyan]{agent_prefix} [DEBUG] Tokens used: {tokens}[/dim cyan]")
                    metrics_logger.total_tokens = tokens
                    metrics_logger.turns += 1
                    metrics_logger.log_event("telemetry", {"tokens": tokens})
            
            if turn_text.strip():
                with open(LOG_FILE, "a", encoding="utf-8") as f:
                    f.write(f"\\n{agent_prefix}\\n{turn_text.strip()}\\n")
                metrics_logger.log_event("text", {"text": turn_text})
            
            dual_print("") # newline after streaming
            
            if codebot_mgr.shared_state['task_complete']:
                dual_print(f"[bold green]{agent_prefix} Task Finished: {codebot_mgr.shared_state['summary']}[/bold green]")
                metrics_logger.finish(success=True, summary=codebot_mgr.shared_state['summary'])
                dual_print(f"[bold green]{agent_prefix} Metrics saved to {metrics_logger.metrics_summary_path}[/bold green]")
                
                if codebot_mgr.depth == 0:
                    # LLM-as-a-judge
                    from evaluator import run_offline_review
                    await run_offline_review(
                        metrics_logger=metrics_logger,
                        prompt=prompt,
                        model_id=codebot_mgr.model_id,
                        base_url=codebot_mgr.base_url,
                        logger=dual_print
                    )
                
                # If this is a subagent, return both the summary and the full text it generated
                summary = codebot_mgr.shared_state['summary']
                if codebot_mgr.depth > 0:
                    return f"{summary}\\n\\n[Subagent Generated Text (contains code blocks)]:\\n{full_generated_text}"
                return summary
                
            if codebot_mgr.shared_state['request_visual_next_turn']:
                codebot_mgr.shared_state['request_visual_next_turn'] = False
                b64 = await codebot_mgr.browser.get_screenshot_base64()
                import base64
                
                parts = [types.Part.from_text(text="Here is the requested screenshot of the current page.")]
                if b64:
                    img_bytes = base64.b64decode(b64)
                    parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
                    
                # Feed visual back to agent
                content = types.Content(role="user", parts=parts)
                continue
                
            if runaway_turn:
                content = types.Content(role="user", parts=[types.Part.from_text(text=f"[SYSTEM HARNESS WARNING]: Your last turn degenerated into an autoregressive loop/gibberish ({runaway_reason}) and was stopped by the execution harness. Please compose yourself and output ONE single tool call IMMEDIATELY without any introductory text or reasoning.")])
                continue

            # If agent didn't finish but stopped, we might need to prompt it to continue.
            content = types.Content(role="user", parts=[types.Part.from_text(text="Please continue or call finish_task.")])

        except asyncio.exceptions.CancelledError:
            # Re-raise if the event loop is actually shutting down
            raise
        except Exception as e:
            dual_print(f"[bold red]{agent_prefix} Error during agent run: {e}[/bold red]")
            return f"Error: {e}"

async def main_async():
    parser = argparse.ArgumentParser(description="Codebot CLI Agent")
    parser.add_argument("--prompt", type=str, help="The task you want the agent to accomplish")
    parser.add_argument("--url", type=str, default="http://localhost:11434/v1", help="Ollama API URL")
    parser.add_argument("--model", type=str, default="openai/gemma4:31b", help="LiteLLM Model ID")
    parser.add_argument("--verbose-llm", action="store_true", help="Log raw LLM requests and responses to logs/llm_raw_requests.log")
    args = parser.parse_args()

    if args.verbose_llm:
        os.makedirs("logs", exist_ok=True)
        log_path = f"logs/llm_raw_requests_{session_id}.log"
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"LLM Raw Requests Log - Session {session_id}\\n")
            
        import httpx
        import json
        old_send = httpx.AsyncClient.send
        
        async def new_send(self, request, **kwargs):
            await request.aread()
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\\n\\n{'='*50}\\n")
                f.write(f"[{datetime.datetime.now()}] --- REQUEST ---\\n")
                f.write(f"URL: {request.url}\\n")
                try:
                    req_text = request.content.decode('utf-8')
                    try:
                        parsed = json.loads(req_text)
                        f.write(json.dumps(parsed, indent=2) + "\\n")
                    except Exception:
                        f.write(req_text + "\\n")
                except Exception:
                    f.write("[Binary or unreadable request body]\\n")
                    
            response = await old_send(self, request, **kwargs)
            await response.aread()
            
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\\n[{datetime.datetime.now()}] --- RESPONSE ---\\n")
                try:
                    res_text = response.content.decode('utf-8')
                    try:
                        parsed = json.loads(res_text)
                        f.write(json.dumps(parsed, indent=2) + "\\n")
                    except Exception:
                        f.write(res_text + "\\n")
                except Exception:
                    f.write("[Binary or unreadable response body]\\n")
            return response
            
        httpx.AsyncClient.send = new_send

    dual_print(Panel.fit("[bold green]Welcome to Codebot CLI Agent[/bold green]"))
    
    if getattr(args, 'verbose_llm', False):
        dual_print(f"[bold yellow]Verbose LLM logging enabled. Check logs/llm_raw_requests_{session_id}.log[/bold yellow]")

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
        
        def create_agent(depth=0, role="Main Orchestrator", persona=""):
            async def subagent_callback(sub_role, sub_persona, sub_task):
                dual_print(f"\n[bold magenta]>>> Spawning Subagent (Depth: {depth+1}, Role: '{sub_role}') >>>[/bold magenta]")
                sub_agent = create_agent(depth=depth+1, role=sub_role, persona=sub_persona)
                sub_session_id = f"subsession_{session_id}_{depth+1}_{int(datetime.datetime.now().timestamp())}"
                
                # Subagent should get max_turns limit to prevent runaway
                result = await execute_agent(sub_agent, sub_task, "cli_user", sub_session_id, max_turns=15)
                dual_print(f"\n[bold magenta]<<< Subagent '{sub_role}' Finished <<<[/bold magenta]")
                return result

            return CodebotAgent(
                browser_manager=browser_manager,
                skills_manager=skills_manager,
                base_url=args.url,
                model_id=args.model,
                log_file=LOG_FILE,
                logger=dual_print,
                depth=depth,
                role=role,
                persona=persona,
                invoke_subagent_callback=subagent_callback
            )
        
        agent_mgr = create_agent()
        global_shared_state = agent_mgr.shared_state
        
        await execute_agent(agent_mgr, prompt, "cli_user", "cli_session_" + session_id)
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
